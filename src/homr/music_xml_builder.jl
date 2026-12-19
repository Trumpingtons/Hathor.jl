# License: AGPL-3.0, with the homr app permission.
#
# Ported from homr (https://github.com/liebharc/homr, commit 59b18cc), Copyright Christian Liebhardt and contributors,
# GNU Affero General Public License 3.0, with the homr app permission (LICENSE_EXCEPTION.md of homr):
# homr/music_xml/tokens.py and builder.py, and the octave helpers of transformer/vocabulary.py.
#
# The symbols of a voice laid out into measures of homr's model of MusicXML: the symbols in groups that start
# together, each with its start in its measure (the symbols say which notes start together, not when); the division
# and the length of the measures found from them; then one handler for each kind of group.

# --- Octaves -------------------------------------------------------------------------------------------------------

"""`octaves_of_clef`: the octaves between written and sounding pitch of a clef, -1 for `clef_G2_8vb`."""
homr_clef_octaves(clef::AbstractString) = endswith(clef, "_8vb") ? -1 : endswith(clef, "_8va") ? 1 : 0

"""`octaves_of_shift`: the octaves between written and sounding pitch of an octave shift, 1 for `octaveShift_8va`."""
homr_shift_octaves(shift::AbstractString) = shift == "octaveShift_8va" ? 1 : shift == "octaveShift_8vb" ? -1 : 0

"""`transpose_octaves`: a pitch such as C4 moved by whole octaves."""
function homr_transpose_octaves(pitch::AbstractString, octaves::Int)
	(octaves == 0 || length(pitch) != 2 || !isdigit(pitch[2])) && return String(pitch)
	"$(pitch[1])$(parse(Int, pitch[2]) + octaves)"
end

"""`split_slur_and_beam`: the value of the slurs and beams, as `slurStart_beamStop`, as its slurs and its beam."""
function homr_split_slur_and_beam(value::AbstractString)
	value in (HOMR_NONOTE, HOMR_EMPTY) && return String(value), HOMR_EMPTY
	parts = split(value, '_')
	beams = [p for p in parts if haskey(HOMR_BEAMS, p)]
	slurs = [p for p in parts if !haskey(HOMR_BEAMS, p)]
	(isempty(slurs) ? HOMR_EMPTY : join(slurs, '_')), (isempty(beams) ? HOMR_EMPTY : String(beams[1]))
end

# --- Groups of symbols (tokens.py) ---------------------------------------------------------------------------------

homr_length(t::HomrToken) = homr_duration(t).fraction

"""A group of symbols that start together (`SymbolChord`), and its start in its measure, in semibreves."""
mutable struct HomrGroup
	symbols::Vector{HomrToken}
	start::Rational{Int}
end

HomrGroup(symbols::Vector{HomrToken}) = HomrGroup(symbols, 0 // 1)

Base.show(io::IO, g::HomrGroup) = print(io, join(string.(g.symbols), '&'))

homr_rhythm(g::HomrGroup) = isempty(g.symbols) ? "" : g.symbols[1].rhythm
homr_is_bar(g::HomrGroup) = homr_is_bar(homr_rhythm(g))
homr_is_multi_rest(g::HomrGroup) = length(g.symbols) == 1 && startswith(homr_rhythm(g), "rest") && endswith(homr_rhythm(g), "m")
homr_is_notes(g::HomrGroup) = !isempty(g.symbols) && homr_is_note_or_rest(g.symbols[1].rhythm) && !homr_is_multi_rest(g)

"""The notes and rests of a group that take time (grace notes do not)."""
homr_timed(g::HomrGroup) = [t for t in g.symbols if homr_is_note_or_rest(t.rhythm) && homr_length(t) > 0]

"""`into_positions`: the group split by the position of its symbols (`upper`, `upper2`...), voices of rests only first."""
function homr_into_positions(g::HomrGroup)
	positions = unique(t.position for t in g.symbols)
	groups = [HomrGroup([t for t in g.symbols if t.position == p], g.start) for p in positions]
	sort(groups; by = c -> !all(t -> startswith(t.rhythm, "rest"), c.symbols), alg = MergeSort)
end

"""
`_split_mixed_chord`: a group of notes that the Transformer joined a clef, key, time signature or bar line to (as a
clef change on one stave on the beat where the other plays) split: clefs, keys and time signatures before the notes,
in the order they come at the start of a line, then the notes, then bar lines and repeats.
"""
function homr_split_mixed_chord(symbols::Vector{HomrToken})
	notes = [t for t in symbols if homr_is_note_or_rest(t.rhythm)]
	(isempty(notes) || length(notes) == length(symbols)) && return [symbols]
	others = [t for t in symbols if !homr_is_note_or_rest(t.rhythm)]
	after = [t for t in others if homr_is_bar(t.rhythm)]
	kinds = String[]
	before = Dict{String, Vector{HomrToken}}()
	for t in others
		homr_is_bar(t.rhythm) && continue
		kind = String(split(split(t.rhythm, '_')[1], '/')[1])
		haskey(before, kind) || (push!(kinds, kind); before[kind] = HomrToken[])
		push!(before[kind], t)
	end
	order = Dict("clef" => 1, "keySignature" => 2, "timeSignature" => 3)
	sort!(kinds; by = k -> get(order, k, 4), alg = MergeSort)
	vcat([before[k] for k in kinds], [notes], [[t] for t in after])
end

"""
`split_mixed_chords`: each group split ([`homr_split_mixed_chord`](@ref)); a bar line split off a group and the bar
line that follows it are one, a repeat or a double bar line kept over a plain one.
"""
function homr_split_mixed_chords(groups::Vector{HomrGroup})
	result = HomrGroup[]
	split_barline = false
	for g in groups
		parts = homr_split_mixed_chord(g.symbols)
		if split_barline && homr_is_bar(g) && length(parts) == 1
			if homr_rhythm(g) == "barline" && homr_rhythm(result[end]) != "barline"
				split_barline = false
				continue
			end
			pop!(result)
		end
		append!(result, HomrGroup.(parts))
		split_barline = length(parts) > 1 && homr_is_bar(result[end])
	end
	result
end

"""
`_set_start_times`: the start of each group in its measure. A group starts when the earliest note still sounding
ends (as homr's training data is grouped), but not before the earlier notes of its own positions have ended.
"""
function homr_set_start_times!(groups::Vector{HomrGroup})
	time = 0 // 1
	sounding = Rational{Int}[]
	voice_free = Dict{String, Rational{Int}}()
	for g in groups
		if homr_is_bar(g)
			g.start = time
			time, sounding, voice_free = 0 // 1, Rational{Int}[], Dict{String, Rational{Int}}()
			continue
		end
		timed = homr_is_notes(g) ? homr_timed(g) : HomrToken[]
		time = max(time, maximum((get(voice_free, t.position, 0 // 1) for t in timed); init = 0 // 1))
		filter!(>(time), sounding)
		g.start = time
		isempty(timed) && continue
		# A position can hold notes of different lengths: the shortest frees it
		for t in sort(timed; by = homr_length, rev = true, alg = MergeSort)
			voice_free[t.position] = time + homr_length(t)
		end
		append!(sounding, [time + homr_length(t) for t in timed])
		time = minimum(sounding)
		filter!(>(time), sounding)
	end
	groups
end

"""`group_into_chords`: the symbols of a voice in groups that start together, each with its start."""
homr_groups(voice::Vector{HomrToken}) =
	homr_set_start_times!(homr_split_mixed_chords([HomrGroup(voice[c]) for c in homr_token_chords(voice)]))

"""
`division_and_measure_lengths`: the division (of a semibreve, the least common multiple of the denominators of the
durations and of a crotchet), the length of the measures under each time signature (the median of those up to the
next one; a time signature without measures after it, as a courtesy one at the end of a system, takes those of the
next), and the length of the measures before the first time signature.
"""
function homr_division_and_measure_lengths(groups::Vector{HomrGroup})
	lengths = vcat([1 // 4], [homr_length(t) for g in groups if homr_is_notes(g) for t in homr_timed(g)])
	division = lcm(denominator.(lengths))
	segments = [Rational{Int}[]]
	leading = Rational{Int}[]
	has_time_signature = false
	ending = 0 // 1
	for g in groups
		if startswith(homr_rhythm(g), "timeSignature")
			if ending > 0
				push!(segments[end], ending)
				ending = 0 // 1
			end
			has_time_signature ? push!(segments, Rational{Int}[]) : (leading = copy(segments[1]))
			has_time_signature = true
		elseif homr_is_bar(g)
			ending > 0 && push!(segments[end], ending)
			ending = 0 // 1
		elseif homr_is_notes(g)
			ending = maximum((g.start + homr_length(t) for t in homr_timed(g)); init = ending)
		end
	end
	ending > 0 && push!(segments[end], ending)
	all_measures = reduce(vcat, segments)
	isempty(all_measures) && return division, fill(1 // 1, length(segments)), 1 // 1
	result = Rational{Int}[]
	following = median(all_measures)
	for segment in reverse(segments)
		isempty(segment) || (following = median(segment))
		push!(result, following)
	end
	reverse!(result)
	division, result, isempty(leading) ? result[1] : median(leading)
end

"""
`time_signature_of`: the beats and beat type of a time signature, such as `timeSignature3/4`. Without a numerator
(`timeSignature/4`) the beats come from the measure length; when that is no whole number of beats, the beat type gets
smaller, so that the measures still fit.
"""
function homr_time_signature_of(rhythm::AbstractString, measure_length::Rational{Int})
	numerator, denominator_text = split(chopprefix(rhythm, "timeSignature"), '/')
	denominator = parse(Int, denominator_text)
	isempty(numerator) || return parse(Int, numerator), denominator
	for candidate in (denominator, 2denominator, 4denominator)
		beats = measure_length * candidate
		(isinteger(beats) && candidate <= 16) && return max(Int(beats), 1), candidate
	end
	# An unusual length, likely a wrong estimate
	max(round(Int, measure_length * denominator), 1), denominator
end

"""`starts_with_time_signature`: whether a time signature comes before the first note, rest or bar line."""
function homr_starts_with_time_signature(groups::Vector{HomrGroup})
	for g in groups
		startswith(homr_rhythm(g), "timeSignature") && return true
		(homr_is_note_or_rest(homr_rhythm(g)) || startswith(homr_rhythm(g), "measureRest") || homr_is_bar(g)) && return false
	end
	false
end

"""`time_signature_length`: the length of a measure of a time signature (beats, beat type), nothing for none."""
function homr_time_signature_length(time)
	time === nothing && return nothing
	beats, beat_type = tryparse(Int, time[1]), tryparse(Int, time[2])
	(beats === nothing || beat_type === nothing || beat_type == 0) && return nothing
	r = beats // beat_type
	r > 0 ? r : nothing
end

# --- The part laid out (builder.py) --------------------------------------------------------------------------------

homr_staff(t::HomrToken) = homr_is_lower(t.position) ? 2 : 1

"""`get_xml_voice`: the voice of a part: the first stave has voices 1 to 4, the second 5 to 8."""
homr_xml_voice(staff::Int, layer::Int) = (staff - 1) * 4 + layer + 1

"""`kind_of`: what a group is, by its first symbol, which says the handler of [`homr_build!`](@ref)."""
function homr_kind(g::HomrGroup)
	t = g.symbols[1]
	r = t.rhythm
	homr_is_note_or_rest(r) && return length(g.symbols) == 1 && endswith(r, "m") ? :multi_rest : :notes
	r == "measureRest" && return :measure_rest
	r == "newline" && return :newline
	startswith(r, "clef") && return :clef
	startswith(r, "keySignature") && return :key
	startswith(r, "timeSignature") && return :time
	homr_is_bar(g) && return :barline
	any(p -> startswith(r, p), ("voltaStart", "voltaStop", "voltaDiscontinue")) && return :volta
	(startswith(r, "dynamic") || startswith(r, "octaveShift") || startswith(t.articulation, "dynamic")) && return :marking
	:unsupported
end

"""
`PartBuilder`: what it keeps between the groups of a part as it lays them out into measures: the groups, the
division, the length of the measures under each time signature, the current measure and time, the octaves of clefs
and of octave shifts by stave, the multi-measure rest still running, the voltas, and on which systems the lower stave
is shown.
"""
mutable struct HomrPartBuilder
	part::HomrXMLPart
	groups::Vector{HomrGroup}
	division::Int
	nominators::Vector{Rational{Int}}
	leading_length::Rational{Int}
	nominator::Rational{Int}
	inherited_time::Union{Nothing, NTuple{2, String}}
	beats::Int
	time_signature_no::Int
	volta_number::Int
	last_volta_measure::Int
	clef_octaves::Dict{Int, Int}
	shift_octaves::Dict{Int, Int}
	time::Int
	rest_measures::Int
	measure::HomrXMLMeasure
	lower_staff_shown::Vector{Bool}
	system_no::Int
end

function HomrPartBuilder(voice::Vector{HomrToken}, part::HomrXMLPart, metronome, inherited_time)
	groups = homr_groups(voice)
	division, nominators, leading_length = homr_division_and_measure_lengths(groups)
	nominator = leading_length
	# Without a time signature at its start, a page continues in the previous page's: the Transformer reads only the
	# beat type, so an estimate from the measure lengths cannot tell 2/2 from 4/4
	inherited_length = homr_time_signature_length(inherited_time)
	if inherited_length !== nothing && !homr_starts_with_time_signature(groups)
		nominator = inherited_length
	else
		inherited_time = nothing
	end
	part.divisions = division ÷ 4
	b = HomrPartBuilder(part, groups, division, nominators, leading_length, nominator, inherited_time, 4 * 16, 0, 1, -10,
		Dict{Int, Int}(), Dict{Int, Int}(), 0, 0, HomrXMLMeasure(1), homr_systems_with_lower_staff(groups), 0)
	metronome === nothing || push!(b.measure.items, metronome)
	b
end

"""For each system of the page, whether its stave image has a lower stave."""
function homr_systems_with_lower_staff(groups::Vector{HomrGroup})
	shown = [false]
	for g in groups
		if homr_kind(g) == :newline
			push!(shown, false)
		elseif any(t -> homr_is_lower(t.position), g.symbols)
			shown[end] = true
		end
	end
	shown
end

homr_divisions(b::HomrPartBuilder, duration::Rational{Int}; minimum::Int = 1) = max(minimum, trunc(Int, duration * b.division))

"""
`show_lower_staff`: a part has a lower stave on every system once one of its systems has, as a lead sheet whose last
systems add a piano; where the stave image has none, it is hidden, not printed with rests. The first measure of a
page says which, and starts a system, as a reader shows or hides a stave by system.
"""
function homr_show_lower_staff!(b::HomrPartBuilder)
	b.part.has_two_staves || return
	shown = b.lower_staff_shown[min(b.system_no + 1, length(b.lower_staff_shown))]
	b.system_no > 0 && shown == b.lower_staff_shown[b.system_no] && return
	b.system_no == 0 && push!(b.measure.items, HomrXMLNewSystem(b.time))
	push!(b.measure.items, HomrXMLStaffDetails(2, shown, b.time))
	if b.system_no == 0 && !shown
		# A lower stave that starts hidden still needs its clef from the start
		clef = homr_first_lower_clef(b)
		clef === nothing || homr_on_clef!(b, clef)
	end
end

function homr_first_lower_clef(b::HomrPartBuilder)
	for g in b.groups
		lower = [t for t in g.symbols if startswith(t.rhythm, "clef") && homr_staff(t) == 2]
		isempty(lower) || return HomrGroup(lower, g.start)
	end
	nothing
end

"""`build`: the part's groups laid out into its measures; the first measure given a time signature when it has none."""
function homr_build!(b::HomrPartBuilder)
	homr_show_lower_staff!(b)
	for (index, g) in enumerate(b.groups)
		b.time = homr_divisions(b, g.start; minimum = 0)
		kind = homr_kind(g)
		if kind == :notes
			homr_on_notes!(b, g)
		elseif kind == :multi_rest
			homr_on_multi_rest!(b, g)
		elseif kind == :measure_rest
			homr_on_measure_rest!(b, g)
		elseif kind == :newline
			homr_on_newline!(b, index)
		elseif kind == :clef
			homr_on_clef!(b, g)
		elseif kind == :key
			push!(b.measure.items, HomrXMLKey(parse(Int, split(g.symbols[1].rhythm, '_')[2]), nothing, b.time))
		elseif kind == :time
			homr_on_time!(b, g)
		elseif kind == :barline
			homr_on_barline!(b, g)
		elseif kind == :volta
			homr_on_volta!(b, g)
		elseif kind == :marking
			homr_on_marking!(b, g)
		else
			@debug "homr: a symbol not supported yet" g.symbols[1]
		end
	end
	measures = b.part.measures
	if homr_has_notes(b.measure) || isempty(measures)
		homr_stop_octave_shifts!(b, b.measure)
		homr_close_measure!(b)
	else
		homr_stop_octave_shifts!(b, measures[end])
	end
	if !any(i -> i isa HomrXMLTime, measures[1].items)
		if b.inherited_time !== nothing
			push!(measures[1].items, HomrXMLTime(b.inherited_time..., 0))
		else
			beats, beat_type = homr_time_signature_of("timeSignature/4", b.leading_length)
			push!(measures[1].items, HomrXMLTime(string(beats), string(beat_type), 0))
		end
	end
	measures
end

"""`close_measure`: the measure ended, and a multi-measure rest written as that many measures."""
function homr_close_measure!(b::HomrPartBuilder)
	homr_mark_whole_measure_rests!(b)
	push!(b.part.measures, b.measure)
	number = b.measure.number
	for _ in 1:b.rest_measures
		number += 1
		filler = HomrXMLMeasure(number; is_rest_filler = true)
		homr_add_measure_rests!(b, filler)
		push!(b.part.measures, filler)
	end
	b.rest_measures = 0
	b.measure = HomrXMLMeasure(number + 1)
end

"""`close_or_reuse_measure`: the measure a bar line ends: the current one, or the last when this has no notes."""
homr_close_or_reuse(b::HomrPartBuilder) = homr_has_notes(b.measure) ? b.measure : isempty(b.part.measures) ? nothing : b.part.measures[end]

function homr_on_notes!(b::HomrPartBuilder, g::HomrGroup)
	for chord in homr_into_positions(g)
		append!(b.measure.items, homr_note_chord(b, chord))
	end
end

function homr_on_multi_rest!(b::HomrPartBuilder, g::HomrGroup)
	if any(i -> i isa HomrXMLMultipleRest, b.measure.items)
		@debug "homr: the measure already has a multi-measure rest"
		return
	end
	measures = parse(Int, replace(split(g.symbols[1].rhythm, '_')[2], "m" => ""))
	push!(b.measure.items, HomrXMLMultipleRest(measures, b.time))
	if measures > 0
		homr_add_measure_rests!(b, b.measure)
		b.rest_measures = measures - 1
	end
end

function homr_on_measure_rest!(b::HomrPartBuilder, g::HomrGroup)
	for rest in sort(g.symbols; by = homr_staff, alg = MergeSort)
		push!(b.measure.items, homr_measure_rest(b, homr_staff(rest)))
	end
end

function homr_on_newline!(b::HomrPartBuilder, index::Int)
	# An octave shift ends with its stave; the next stave repeats it when it goes on
	homr_stop_octave_shifts!(b, b.measure)
	if index != length(b.groups)
		push!(b.measure.items, HomrXMLNewSystem(b.time))
		b.system_no += 1
		homr_show_lower_staff!(b)
	end
end

function homr_on_clef!(b::HomrPartBuilder, g::HomrGroup)
	for clef in g.symbols
		startswith(clef.rhythm, "clef") || continue
		sign_and_line = split(clef.rhythm, '_')[2]
		octaves = homr_clef_octaves(clef.rhythm)
		staff = homr_staff(clef)
		push!(b.measure.items, HomrXMLClef(staff, string(sign_and_line[1]), string(sign_and_line[2]), octaves, b.time))
		b.clef_octaves[staff] = octaves
	end
end

function homr_on_time!(b::HomrPartBuilder, g::HomrGroup)
	b.nominator = b.nominators[min(b.time_signature_no + 1, length(b.nominators))]
	b.time_signature_no += 1
	b.beats, denominator = homr_time_signature_of(g.symbols[1].rhythm, b.nominator)
	b.nominator = b.beats // denominator
	push!(b.measure.items, HomrXMLTime(string(b.beats), string(denominator), b.time))
end

# The signs of a repeat for the right bar line of the measure it ends (nothing: it ends none) and for the left bar line
# of the next measure
const HOMR_REPEAT_SIGNS = Dict(
	"repeatStart" => (nothing, [HomrXMLRepeat("forward")]),
	"repeatEnd" => ([HomrXMLRepeat("backward")], HomrXMLRepeat[]),
	"repeatEndStart" => ([HomrXMLRepeat("backward")], [HomrXMLRepeat("forward")]))

"""`_bar_style`: the style of a bar line; none for a plain one, which comes with every measure."""
homr_bar_style(rhythm::AbstractString) = rhythm == "barline" ? HomrXMLBarStyle[] : [HomrXMLBarStyle(get(HOMR_BAR_STYLES, rhythm, "light-light"))]

"""`_add_signs`: the signs added to a bar line, a repeat only when it has none."""
function homr_add_signs!(barline::HomrXMLBarline, signs)
	for sign in signs
		if sign isa HomrXMLRepeat && any(c -> c isa HomrXMLRepeat, barline.children)
			@debug "homr: the bar line already has a repeat"
			continue
		end
		push!(barline.children, sign)
	end
end

"""
`on_barline`: a bar line or repeat. A sign that ends a measure goes to its right bar line and closes it; when the
measure has no notes yet (the sign is at the start of a line, or right after another) it belongs to the measure
before. The first measure is kept without notes: it is a pickup in which this part has nothing.
"""
function homr_on_barline!(b::HomrPartBuilder, g::HomrGroup)
	rhythm = homr_rhythm(g)
	right, left = get(HOMR_REPEAT_SIGNS, rhythm, (homr_bar_style(rhythm), HomrXMLRepeat[]))
	if right !== nothing
		is_empty_pickup = occursin("barline", rhythm) && isempty(b.part.measures)
		ending = is_empty_pickup ? b.measure : homr_close_or_reuse(b)
		ending !== nothing && !isempty(right) && homr_add_signs!(homr_barline!(ending, "right"), right)
		ending === b.measure && homr_close_measure!(b)
	elseif homr_has_notes(b.measure)
		homr_close_measure!(b)   # the repeated section starts with the next measure
	end
	isempty(left) || homr_add_signs!(homr_barline!(b.measure, "left"), left)
end

function homr_on_volta!(b::HomrPartBuilder, g::HomrGroup)
	if startswith(homr_rhythm(g), "voltaStart")
		b.volta_number = b.measure.number == b.last_volta_measure + 1 ? b.volta_number + 1 : 1
		push!(homr_barline!(b.measure, "left").children, HomrXMLEnding("start", b.volta_number))
		return
	end
	# A stop comes after the bar line that ended the volta's last measure
	stopped = homr_close_or_reuse(b)
	if stopped !== nothing
		b.last_volta_measure = stopped.number
		kind = startswith(homr_rhythm(g), "voltaStop") ? "stop" : "discontinue"
		push!(homr_barline!(stopped, "right").children, HomrXMLEnding(kind, b.volta_number))
	end
end

function homr_on_marking!(b::HomrPartBuilder, g::HomrGroup)
	for marking in g.symbols
		startswith(marking.rhythm, "octaveShift") ? homr_octave_shift!(b, marking) : homr_dynamic!(b, marking)
	end
end

"""`measure_rest`: a rest that fills the measure, as on a stave a system hides."""
homr_measure_rest(b::HomrPartBuilder, staff::Int) =
	HomrXMLNote(staff, 1; is_measure_rest = true, duration = homr_divisions(b, b.nominator))

"""`mark_whole_measure_rests`: a semibreve rest alone on its stave fills the measure in any metre, as in 9/8."""
function homr_mark_whole_measure_rests!(b::HomrPartBuilder)
	notes = homr_notes(b.measure)
	for staff in unique(n.staff for n in notes)
		on_staff = [n for n in notes if n.staff == staff && !n.is_grace]
		length(on_staff) == 1 || continue
		rest = on_staff[1]
		if homr_is_rest(rest) && rest.type == "whole" && rest.dots == 0 && rest.time_modification === nothing
			rest.is_measure_rest = true
			rest.start = 0
			rest.duration = homr_divisions(b, b.nominator)
		end
	end
end

function homr_add_measure_rests!(b::HomrPartBuilder, m::HomrXMLMeasure)
	for staff in (b.part.has_two_staves ? (1, 2) : (1,))
		push!(m.items, homr_measure_rest(b, staff))
	end
end

function homr_dynamic!(b::HomrPartBuilder, t::HomrToken)
	marks = Tuple{String, Union{Nothing, String}}[]
	if startswith(t.rhythm, "dynamic")
		name = split(t.rhythm, '_'; limit = 2)[2]
		# dynamic_empty is a marking of a modifier only (più), not an element of MusicXML
		name == "empty" || push!(marks, (String(name), nothing))
	end
	if startswith(t.articulation, "dynamic")
		push!(marks, ("other-dynamics", replace(split(t.articulation, '_'; limit = 2)[2], "piu" => "più")))
	end
	isempty(marks) || push!(b.measure.items, HomrXMLDynamics(homr_staff(t), marks, b.time))
end

function homr_octave_shift!(b::HomrPartBuilder, t::HomrToken)
	staff = homr_staff(t)
	if get(b.shift_octaves, staff, 0) != 0
		push!(b.measure.items, HomrXMLOctaveShift(staff, "stop", "above", b.time))
		b.shift_octaves[staff] = 0
	end
	t.rhythm == "octaveShiftStop" && return
	octaves = homr_shift_octaves(t.rhythm)
	if octaves == 0
		@debug "homr: an unknown octave shift" t
		return
	end
	# MusicXML names the direction the notes are printed in: 8va is down
	type, placement = octaves > 0 ? ("down", "above") : ("up", "below")
	push!(b.measure.items, HomrXMLOctaveShift(staff, type, placement, b.time))
	b.shift_octaves[staff] = octaves
end

"""`stop_octave_shifts`: a shift stops after the last note of its measure."""
function homr_stop_octave_shifts!(b::HomrPartBuilder, m::HomrXMLMeasure)
	for (staff, octaves) in sort(collect(b.shift_octaves))
		octaves == 0 || push!(m.items, HomrXMLOctaveShift(staff, "stop", "above", homr_end(m)))
	end
	empty!(b.shift_octaves)
end

"""`_group_notes`: the notes of a position by their duration, the shortest first; grace notes 0, notes without a duration the longest."""
function homr_group_notes(notes::Vector{HomrToken})
	longest = maximum(homr_length, notes)
	groups = Dict{Rational{Int}, Vector{HomrToken}}()
	for t in notes
		d = occursin('G', t.rhythm) ? 0 // 1 : homr_length(t) == 0 ? longest : homr_length(t)
		push!(get!(groups, d, HomrToken[]), t)
	end
	sort(collect(groups); by = first)
end

"""`note_chord`: the notes of one position: a chord for each duration, a rest after the notes."""
function homr_note_chord(b::HomrPartBuilder, chord::HomrGroup)
	start = homr_divisions(b, chord.start; minimum = 0)
	result = HomrXMLNote[]
	for (layer, (duration, symbols)) in enumerate(homr_group_notes(chord.symbols))
		notes = [t for t in symbols if !(t.pitch in (HOMR_EMPTY, HOMR_NONOTE))]
		rests = [t for t in symbols if t.pitch in (HOMR_EMPTY, HOMR_NONOTE)]
		for (i, t) in enumerate(notes)
			push!(result, homr_note(b, t, layer - 1, i > 1, start))
		end
		# A grace note without a pitch would be a rest that takes no time; of several rests, the first
		!isempty(rests) && duration > 0 && push!(result, homr_note(b, rests[1], layer - 1, false, start))
	end
	result
end

"""The name of a note value of **kern: of the plain value of a tuplet, as for a grace note in one (`12` an eighth)."""
homr_type_name(kern::Int) = HOMR_DURATION_NAMES[kern == 0 || ispow2(kern) ? kern : prevpow(2, kern)]

"""`note`: a note or rest of the model from a symbol, its pitch the sounding one (clef and octave shift applied)."""
function homr_note(b::HomrPartBuilder, t::HomrToken, layer::Int, is_chord::Bool, start::Int)
	staff = homr_staff(t)
	duration = homr_duration(t)
	note = HomrXMLNote(staff, homr_xml_voice(staff, layer); is_chord, start)
	note.is_grace = occursin('G', t.rhythm)
	note.position = t.position
	if t.pitch == HOMR_EMPTY
		note.is_measure_rest = duration.fraction == 0
	elseif t.pitch == HOMR_NONOTE
		@debug "homr: a note without a pitch" t
	else
		sounding = homr_transpose_octaves(t.pitch, get(b.clef_octaves, staff, 0) + get(b.shift_octaves, staff, 0))
		note.pitch = HomrXMLPitch(sounding[1:1], sounding[2:end], nothing)
		if t.lift == HOMR_NONOTE
			@debug "homr: a note with an invalid lift" t
		elseif t.lift != HOMR_EMPTY
			note.pitch.alter = HOMR_LIFT_TO_ALTER[t.lift]
		end
	end
	if note.is_grace
		note.type = homr_type_name(duration.kern)
	elseif duration.fraction > 0
		note.duration = max(1, trunc(Int, duration.fraction * b.division))
		note.type = HOMR_DURATION_NAMES[duration.kern == 0 ? 1 : duration.kern]
	else
		note.duration = b.beats
		note.type = HOMR_DURATION_NAMES[0]
	end
	note.dots = duration.dots
	duration.actual != duration.normal && (note.time_modification = (duration.actual, duration.normal))
	slurs, beam = homr_split_slur_and_beam(t.slur)
	haskey(HOMR_BEAMS, beam) && note.pitch !== nothing && (note.beam_state = HOMR_BEAMS[beam])   # completed by homr_convert_beams!
	homr_add_articulations!(note, t.articulation)
	homr_add_slurs!(note, slurs, staff)
	t.place === nothing || (note.image_position = (round(Int, t.place[1]), round(Int, t.place[2])))
	note
end

function homr_add_articulations!(note::HomrXMLNote, articulations::AbstractString)
	startswith(articulations, "dynamic") && return
	for a in split(articulations, '_')
		isempty(a) && continue
		if a == HOMR_NONOTE
			@debug "homr: a note without a valid articulation" articulations
			continue
		end
		haskey(HOMR_ARTICULATIONS, a) || throw(ArgumentError("homr: an articulation not supported, $(a)"))
		container, tag = HOMR_ARTICULATIONS[a]
		if container == ""
			push!(note.direct, tag)
		elseif container == "articulations"
			push!(note.articulations, tag)
		elseif a == "tremolo"
			note.has_tremolo = true
		else
			push!(note.ornaments, tag)
		end
	end
end

const HOMR_SLUR_TYPES = Dict("slurStart" => ["start"], "slurStop" => ["stop"], "slurStart_slurStop" => ["stop", "start"])

function homr_add_slurs!(note::HomrXMLNote, slurs::AbstractString, number::Int)
	if slurs == HOMR_NONOTE
		@debug "homr: a note without valid slurs" slurs
	elseif !(slurs in ("_", ""))
		haskey(HOMR_SLUR_TYPES, slurs) || throw(ArgumentError("homr: slurs not supported, $(slurs)"))
		append!(note.slurs, [HomrXMLSlur(type, number) for type in HOMR_SLUR_TYPES[slurs]])
	end
end
