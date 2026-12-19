# License: AGPL-3.0, with the homr app permission.
#
# Ported from homr (https://github.com/liebharc/homr, commit 59b18cc), Copyright Christian Liebhardt and contributors,
# GNU Affero General Public License 3.0, with the homr app permission (LICENSE_EXCEPTION.md of homr):
# homr/staff_parsing.py (parse_staffs and what it calls) and the clean-up of transformer/vocabulary.py
# (remove_duplicated_symbols, sort_token_chords).
#
# The voices of a page: the staves read on each system joined, system after system, into one list of symbols for each
# stave of the score (a grand staff one voice), a system that hides a stave given rests in its place; then each voice
# cleaned up: tuplets the Transformer adds too eagerly taken out, symbols of a lower stave without a clef moved up, notes
# read twice in a chord dropped, clefs, keys and time signatures that do not change dropped, and the triplets printed
# without their 3 restored.

# --- Chords --------------------------------------------------------------------------------------------------------

"""
`_group_into_chords`: the indices of the symbols of each chord, a `chord` symbol joining the symbols on either side of
it (a `chord` with nothing before it joins nothing).
"""
function homr_chord_indices(symbols::Vector{HomrToken})
	chords = Vector{Int}[]
	in_chord = false
	for (i, t) in enumerate(symbols)
		if t.rhythm == "chord"
			in_chord = true
		elseif in_chord && !isempty(chords)
			push!(chords[end], i)
			in_chord = false
		else
			push!(chords, [i])
			in_chord = false
		end
	end
	chords
end

"""`_group_into_chords`: the symbols in chords ([`homr_chord_indices`](@ref))."""
homr_group_chords(symbols::Vector{HomrToken}) = [symbols[c] for c in homr_chord_indices(symbols)]

"""`_flatten_chords`: the chords as symbols again, a `chord` between the symbols of each."""
function homr_flatten_chords(chords::Vector{Vector{HomrToken}})
	result = HomrToken[]
	for chord in chords, (k, t) in enumerate(chord)
		k > 1 && push!(result, HomrToken("chord"))
		push!(result, t)
	end
	result
end

"""
`sort_token_chords`: the indices of the symbols of each chord ([`homr_chord_indices`](@ref)), the symbols
of a chord ordered by their tokens, written as text, from the last to the first.
"""
homr_token_chords(symbols::Vector{HomrToken}) =
	[sort(c; by = i -> string(symbols[i]), rev = true, alg = MergeSort) for c in homr_chord_indices(symbols)]

homr_is_bar(rhythm::AbstractString) = occursin("barline", rhythm) || occursin("repeat", rhythm)

# --- The clean-up of a voice ---------------------------------------------------------------------------------------

"""`_group_into_measures`: the chords in measures, each ending with its bar line."""
function homr_group_measures(chords::Vector{Vector{HomrToken}})
	measures = Vector{Vector{HomrToken}}[]
	current = Vector{HomrToken}[]
	for chord in chords
		push!(current, chord)
		if !isempty(chord) && homr_is_bar(chord[1].rhythm)
			push!(measures, current)
			current = Vector{HomrToken}[]
		end
	end
	isempty(current) || push!(measures, current)
	measures
end

"""`_get_duration_of_measure`: the sum, over the chords of a measure, of the shortest note or rest of each."""
function homr_measure_duration(measure::Vector{Vector{HomrToken}})
	total = 0 // 1
	for chord in measure
		durations = [d for t in chord if homr_is_note_or_rest(t.rhythm) for d in (homr_duration(t).fraction,) if d > 0]
		isempty(durations) || (total += minimum(durations))
	end
	total
end

"""
`_fix_over_eager_tuplets`: the Transformer adds too many tuplets, so the tuplets of each measure shorter than a typical
measure (the median, the upper of two) are taken out.
"""
function homr_fix_tuplets(chords::Vector{Vector{HomrToken}})
	measures = homr_group_measures(chords)
	durations = sort(homr_measure_duration.(measures))
	typical = isempty(durations) ? 0 // 1 : durations[length(durations) ÷ 2 + 1]
	result = Vector{HomrToken}[]
	for measure in measures
		if homr_measure_duration(measure) < typical
			append!(result, [homr_remove_tuplet.(chord) for chord in measure])
		else
			append!(result, measure)
		end
	end
	result
end

"""
`_only_keep_lower_staff_if_there_is_a_clef`: the symbols of the lower stave of a grand staff kept there only from a
clef of the lower stave in the first five chords of a line on; the others moved to the upper stave. Decided line by
line (each ends with `newline`), as a voice can join single staves and grand staffs.
"""
function homr_keep_lower_with_clef(chords::Vector{Vector{HomrToken}})
	has_lower_clef = false
	line_start = 1
	result = Vector{HomrToken}[]
	for (i, chord) in enumerate(chords)
		if any(t -> t.rhythm == "newline", chord)
			has_lower_clef = false
			line_start = i + 1
		end
		kept = HomrToken[]
		for t in chord
			if has_lower_clef
				push!(kept, t)
			elseif i - line_start < 5 && startswith(t.rhythm, "clef") && homr_is_lower(t.position)
				has_lower_clef = true
				push!(kept, t)
			else
				push!(kept, homr_to_upper(t))
			end
		end
		push!(result, kept)
	end
	result
end

"""
`_remove_duplicated_piches`: a note read twice in a chord, at the same pitch on the same stave, kept once, the longer
of the two in place of the first.
"""
function homr_remove_duplicated_pitches(chord::Vector{HomrToken})
	(length(chord) <= 1 || !homr_is_note_or_rest(chord[1].rhythm)) && return chord
	by_pitch = Dict{String, HomrToken}()
	order = String[]
	for t in chord
		key = t.pitch * " " * t.position
		if haskey(by_pitch, key)
			homr_duration(t).fraction > homr_duration(by_pitch[key]).fraction && (by_pitch[key] = t)
		else
			by_pitch[key] = t
			push!(order, key)
		end
	end
	[by_pitch[k] for k in order]
end

"""
`_remove_redudant_clefs_keys_and_time_signatures`: each clef (of the upper and of the lower stave), key and time
signature kept only where it changes.
"""
function homr_remove_repeated_signs(chords::Vector{Vector{HomrToken}})
	clef_upper, clef_lower, key, time = "", "", "", ""
	map(chords) do chord
		result = HomrToken[]
		for t in chord
			if startswith(t.rhythm, "clef")
				if !homr_is_lower(t.position)
					t.rhythm == clef_upper && continue
					clef_upper = t.rhythm
				else
					t.rhythm == clef_lower && continue
					clef_lower = t.rhythm
				end
			elseif startswith(t.rhythm, "keySignature")
				t.rhythm == key && continue
				key = t.rhythm
			elseif startswith(t.rhythm, "timeSignature")
				t.rhythm == time && continue
				time = t.rhythm
			end
			push!(result, t)
		end
		result
	end
end

"""
	homr_remove_duplicated_symbols(symbols::Vector{HomrToken}; cleanup_tuplets = true) -> Vector{HomrToken}

`remove_duplicated_symbols`: a voice cleaned up: the tuplets of measures shorter than a typical one taken out and
the symbols of a lower stave without its clef moved up ([`homr_fix_tuplets`](@ref),
[`homr_keep_lower_with_clef`](@ref)), unless `cleanup_tuplets` is false; notes read twice in a chord kept once
([`homr_remove_duplicated_pitches`](@ref)); clefs, keys and time signatures that do not change dropped
([`homr_remove_repeated_signs`](@ref)).
"""
function homr_remove_duplicated_symbols(symbols::Vector{HomrToken}; cleanup_tuplets::Bool = true)
	chords = homr_group_chords(symbols)
	if cleanup_tuplets
		chords = homr_keep_lower_with_clef(homr_fix_tuplets(chords))
	end
	homr_flatten_chords(homr_remove_repeated_signs(homr_remove_duplicated_pitches.(chords)))
end

# --- The voices of a page ------------------------------------------------------------------------------------------

"""`_layout`: whether each stave of a system is a grand staff."""
homr_layout(row::Vector{HomrStaveReading}) = Tuple(r.grandstaff for r in row)

"""The increasing `k`-tuples of 1 to `n`, in order (`itertools.combinations`)."""
function homr_combinations(n::Int, k::Int)
	result = Vector{Int}[]
	c = Int[]
	function extend(from)
		length(c) == k && return push!(result, copy(c))
		for i in from:n - (k - length(c)) + 1
			push!(c, i)
			extend(i + 1)
			pop!(c)
		end
	end
	extend(1)
	result
end

"""
`_slots_in_layout`: the staves of `layout` that the staves of a system (`row`, whether each is a grand staff) are;
nothing when that is not certain, as when a system shows only the piano and hides the voice.
"""
function homr_slots(row::Tuple, layout::Tuple)
	matches = [c for c in homr_combinations(length(layout), length(row)) if all(layout[c[k]] == row[k] for k in eachindex(row))]
	length(matches) == 1 ? matches[1] : nothing
end

"""
`_assign_parts`: for each system, the parts its staves belong to, the parts being the staves of the largest system;
nothing when a system does not fit into it in one way only.
"""
function homr_assign_parts(layouts::Vector{<:Tuple})
	distinct = unique(layouts)
	largest = distinct[argmax(length.(distinct))]
	any(l -> length(l) == length(largest) && l != largest, distinct) && return nothing
	parts = Vector{Int}[]
	for l in layouts
		slots = homr_slots(l, largest)
		slots === nothing && return nothing
		push!(parts, slots)
	end
	parts
end

"""`_leading_signs`: the clefs, keys or time signatures (by `prefixes`) before the first note or rest, a `chord` joining two that are of a clef."""
function homr_leading_signs(symbols::Vector{HomrToken}, prefixes::Tuple)
	result = HomrToken[]
	signs(t) = any(p -> startswith(t.rhythm, p), prefixes)
	for t in symbols
		(homr_is_note_or_rest(t.rhythm) || startswith(t.rhythm, "measureRest") || occursin("barline", t.rhythm)) && break
		signs(t) || continue
		if !isempty(result) && signs(result[end]) && any(r -> startswith(r.rhythm, "clef"), (result[end], t))
			push!(result, HomrToken("chord"))
		end
		push!(result, t)
	end
	result
end

"""
`_measure_rests_like`: the symbols of a stave that a system hides: a whole-measure rest for each measure of the
symbols of another stave of the system (`symbols`), with the same bar lines; first the clefs of the hidden stave, when
known, and the key and time signature of the stave shown, so that the hidden part has them from its first measure.
"""
function homr_measure_rests_like(symbols::Vector{HomrToken}, grandstaff::Bool, clefs)
	positions = grandstaff ? ("upper", "lower") : ("upper",)
	result = HomrToken[]
	clefs === nothing || append!(result, clefs)
	append!(result, [t for t in homr_leading_signs(symbols, ("keySignature", "timeSignature")) if t.rhythm != "chord"])
	in_measure = false
	for t in symbols
		if homr_is_note_or_rest(t.rhythm) && !in_measure
			for (i, position) in enumerate(positions)
				i > 1 && push!(result, HomrToken("chord"))
				push!(result, HomrToken("measureRest"; position))
			end
			in_measure = true
		elseif homr_is_bar(t.rhythm)
			push!(result, HomrToken(t.rhythm))
			in_measure = false
		end
	end
	result
end

"""`_clean_up_voice`: a voice cleaned up ([`homr_remove_duplicated_symbols`](@ref)) and its unmarked triplets restored ([`homr_restore_triplets`](@ref))."""
homr_clean_up_voice(symbols::Vector{HomrToken}) = homr_restore_triplets(homr_remove_duplicated_symbols(symbols))

"""
	homr_voices(readings::Vector{Vector{HomrStaveReading}}) -> Vector{Vector{HomrToken}}

`parse_staffs`: the voices of a page from what homr reads on the staves of each system ([`homr_read_staves`](@ref)):
for each stave of the score (a grand staff is one), its symbols on each system, from the top, each system's ending with
`newline`, and cleaned up ([`homr_clean_up_voice`](@ref)).

When the systems have different numbers of staves, the staves of each are matched to those of the largest system,
and a stave a system hides is given a whole-measure rest for each measure of the system
([`homr_measure_rests_like`](@ref)); when they cannot be matched in one way only, each stave is read on its own, all
of them one voice.
"""
function homr_voices(readings::Vector{Vector{HomrStaveReading}})
	rows = [row for row in readings if !isempty(row)]
	isempty(rows) && return Vector{HomrToken}[]
	parts = [collect(1:length(row)) for row in rows]
	if length(unique(length.(rows))) > 1
		assigned = homr_assign_parts(homr_layout.(rows))
		if assigned === nothing
			rows = [[r] for row in rows for r in row]
			parts = [[1] for _ in rows]
		else
			parts = assigned
		end
	end
	voices = maximum(length, rows)
	layout = homr_layout(rows[findfirst(row -> length(row) == voices, rows)])
	results = Dict{Tuple{Int, Int}, Vector{HomrToken}}()
	for (i, row) in enumerate(rows), (k, voice) in enumerate(parts[i])
		isempty(row[k].symbols) || (results[(i, voice)] = row[k].symbols)
	end
	map(1:voices) do voice
		symbols_of_voice = HomrToken[]
		for (i, slots) in enumerate(parts)
			symbols = get(results, (i, voice), nothing)
			shown = [results[(i, v)] for v in slots if haskey(results, (i, v))]
			if !(voice in slots) && !isempty(shown)
				ordered = sort(collect(keys(results)))
				key = findfirst(k -> k[2] == voice, ordered)
				key === nothing || (key = ordered[key])
				clefs = key === nothing ? nothing : homr_leading_signs(results[key], ("clef",))
				symbols = homr_measure_rests_like(shown[1], layout[voice], clefs)
			end
			symbols === nothing && continue
			append!(symbols_of_voice, symbols)
			push!(symbols_of_voice, HomrToken("newline"))
		end
		homr_clean_up_voice(symbols_of_voice)
	end
end
