# License: AGPL-3.0, with the homr app permission.
#
# Ported from homr (https://github.com/liebharc/homr, commit 59b18cc), Copyright Christian Liebhardt and contributors,
# GNU Affero General Public License 3.0, with the homr app permission (LICENSE_EXCEPTION.md of homr):
# homr/triplet_restoration.py.
#
# Triplets printed without their 3. Many editions print the 3 only on the first triplets of a passage, or not at all,
# and the Transformer reads such a triplet as three plain notes: three eighths that take a beat and a half, not one.
#
# The symbols of a measure tell which notes start together, and the timing follows from that: a chord starts when the
# earliest note still sounding ends. In music a voice carries on where its previous note ended; if three triplet eighths
# are read as plain eighths while the other hand plays a crotchet, the crotchet ends before the notes it leads to start.
# So in each measure that does not make sense in this way, three notes in a row of the same plain value are taken as a
# triplet when that leaves fewer places where a voice does not carry on.

# Six eighths against a minim meet it only if both threes are triplets, so threes that follow each other are tried
# together too, up to this many
const HOMR_MAX_THREES_IN_A_ROW = 4

# One or two measures that make more sense with a triplet are usually misread in some other way: music with triplets
# has several. A voice of a page that shows triplets of a note value in fewer places than this shows none; threes taken
# together count as one place.
const HOMR_MIN_TRIPLETS_ON_A_PAGE = 3

# A "measure" longer than this many semibreves is music without bar lines, or with bar lines not found
const HOMR_MAX_MEASURE_LENGTH = 2

const HOMR_PLAIN = r"^(note|rest)_(4|8|16|32|64)$"

# A note or rest of a measure: its voice (its position), its duration and its index in the symbols
const HomrTimedNote = Tuple{String, Rational{Int}, Int}

"""`_as_triplet`: a plain note or rest as a member of a triplet (`note_8` as `note_12`)."""
function homr_as_triplet(t::HomrToken)
	m = match(HOMR_PLAIN, t.rhythm)
	m === nothing ? t : homr_with(t; rhythm = "$(m[1])_$(parse(Int, m[2]) * 3 ÷ 2)")
end

"""`_split_into_measures`: the chords of notes and rests of each measure (multi-measure rests left out)."""
function homr_triplet_measures(symbols::Vector{HomrToken})
	measures = [Vector{HomrTimedNote}[]]
	for chord in homr_token_chords(symbols)
		rhythm = symbols[chord[1]].rhythm
		if homr_is_bar(rhythm)
			push!(measures, Vector{HomrTimedNote}[])
		elseif homr_is_note_or_rest(rhythm) && !endswith(rhythm, "m")
			push!(measures[end], HomrTimedNote[(symbols[i].position, homr_duration(symbols[i]).fraction, i)
				for i in chord if homr_is_note_or_rest(symbols[i].rhythm)])
		end
	end
	measures
end

"""
`_play`: the measure timed: a chord starts when the earliest note still sounding ends, the notes of `triplets` played
as members of a triplet. For each chord, its start and the voice and the end of each of its notes.
"""
function homr_play(measure::Vector{Vector{HomrTimedNote}}, triplets::BitSet = BitSet())
	clock = 0 // 1
	sounding = Rational{Int}[]
	played = Tuple{Rational{Int}, Vector{Tuple{String, Rational{Int}}}}[]
	for chord in measure
		notes = Tuple{String, Rational{Int}}[]
		for (voice, duration, index) in chord
			held = index in triplets ? duration * 2 // 3 : duration
			held > 0 && push!(notes, (voice, clock + held))
		end
		push!(played, (clock, notes))
		if !isempty(notes)
			append!(sounding, last.(notes))
			clock = minimum(e for e in sounding if e > clock)
			filter!(>(clock), sounding)
		end
	end
	played
end

"""
`_count_breaks`: the places where a voice does not carry on where its previous note ended, and the voices that end
before the measure does: how many, and their total size.
"""
function homr_count_breaks(measure::Vector{Vector{HomrTimedNote}}, triplets::BitSet = BitSet())
	end_of_voice = Dict{String, Rational{Int}}()
	breaks, total = 0, 0 // 1
	for (start, notes) in homr_play(measure, triplets)
		ends = Dict{String, Rational{Int}}()
		for (voice, e) in notes
			ends[voice] = max(get(ends, voice, e), e)
		end
		for voice in keys(ends)
			if haskey(end_of_voice, voice) && end_of_voice[voice] != start
				breaks += 1
				total += abs(start - end_of_voice[voice])
			end
		end
		merge!(end_of_voice, ends)
	end
	if !isempty(end_of_voice)
		end_of_measure = maximum(values(end_of_voice))
		for e in values(end_of_voice)
			if e != end_of_measure
				breaks += 1
				total += end_of_measure - e
			end
		end
	end
	(breaks, total)
end

homr_played_length(measure::Vector{Vector{HomrTimedNote}}) =
	maximum((e for (_, notes) in homr_play(measure) for (_, e) in notes); init = 0 // 1)

# Threes by their places in the measure and their note value: the indices of their notes and whether they start off the beat
const HomrThrees = Vector{Tuple{Vector{Int}, String, BitSet, Bool}}

"""
`_find_single_threes`: three chords in a row in one voice with the same plain note value, at least one a note; voices
that go through the same three chords with the same value make one three. A three is off the beat when it does not
start a whole number of threes into its run of equal notes: taking any three notes of a run as a triplet closes the
same gap, so this tells them apart.
"""
function homr_single_threes(measure::Vector{Vector{HomrTimedNote}}, symbols::Vector{HomrToken})
	found = HomrThrees()
	position_of = Dict{Tuple{Vector{Int}, String}, Int}()
	for voice in sort(unique(v for chord in measure for (v, _, _) in chord))
		chords = [(place, [index for (v, _, index) in chord if v == voice]) for (place, chord) in enumerate(measure)]
		filter!(c -> !isempty(c[2]), chords)
		note_values = map(chords) do (_, notes)
			matches = [match(HOMR_PLAIN, symbols[i].rhythm) for i in notes]
			all(!isnothing, matches) || return nothing
			plain = unique(m[2] for m in matches)
			length(plain) == 1 ? String(plain[1]) : nothing
		end
		start_of_run = 1
		for (i, value) in enumerate(note_values)
			i > 1 && (value === nothing || value != note_values[i - 1]) && (start_of_run = i)
			(value === nothing || i + 2 > length(note_values) || !all(==(value), note_values[i:i + 2])) && continue
			in_voice = [index for (_, notes) in chords[i:i + 2] for index in notes]
			any(index -> startswith(symbols[index].rhythm, "note"), in_voice) || continue
			key = ([place for (place, _) in chords[i:i + 2]], value)
			off_beat = (i - start_of_run) % 3 != 0
			if haskey(position_of, key)
				_, _, indices, earlier = found[position_of[key]]
				found[position_of[key]] = (key..., union(indices, in_voice), earlier || off_beat)
			else
				push!(found, (key..., BitSet(in_voice), off_beat))
				position_of[key] = length(found)
			end
		end
	end
	found
end

"""`_add_following_three`: each run of threes made longer by the three that follows it directly in the same voices."""
function homr_following_threes(in_a_row::HomrThrees, single::HomrThrees, measure::Vector{Vector{HomrTimedNote}}, symbols::Vector{HomrToken})
	longer = HomrThrees()
	for (places, value, indices, off_beat) in in_a_row
		voices = Set(symbols[i].position for i in indices)
		next_place = findfirst(p -> p > places[end] && any(v in voices for (v, _, _) in measure[p]), eachindex(measure))
		for (next_places, next_value, next_indices, _) in single
			if next_value == value && next_places[1] == next_place && isdisjoint(indices, next_indices) &&
					Set(symbols[i].position for i in next_indices) == voices
				push!(longer, ([places; next_places], value, union(indices, next_indices), off_beat))
			end
		end
	end
	longer
end

"""`_find_threes`: the threes of a measure, and the threes that follow each other directly as one, by their notes."""
function homr_threes(measure::Vector{Vector{HomrTimedNote}}, symbols::Vector{HomrToken})
	single = homr_single_threes(measure, symbols)
	threes = Dict{BitSet, Bool}(indices => off_beat for (_, _, indices, off_beat) in single)
	in_a_row = single
	for _ in 1:HOMR_MAX_THREES_IN_A_ROW - 1
		in_a_row = homr_following_threes(in_a_row, single, measure, symbols)
		for (_, _, indices, off_beat) in in_a_row
			get!(threes, indices, off_beat)
		end
	end
	sort(collect(threes); by = p -> collect(p.first))
end

"""
`_choose_triplets`: threes taken as triplets, the most helpful first (the fewest and smallest breaks, then on the
beat, then the earliest), as long as each leaves fewer places in the measure where a voice does not carry on.
"""
function homr_choose_triplets(measure::Vector{Vector{HomrTimedNote}}, symbols::Vector{HomrToken})
	chosen = BitSet[]
	triplets = BitSet()
	breaks = homr_count_breaks(measure)
	(breaks[1] == 0 || homr_played_length(measure) > HOMR_MAX_MEASURE_LENGTH) && return chosen
	threes = homr_threes(measure, symbols)
	while true
		trials = [(homr_count_breaks(measure, union(triplets, indices)), off_beat, collect(indices), indices)
			for (indices, off_beat) in threes if isdisjoint(indices, triplets)]
		isempty(trials) && break
		best = trials[1]
		for t in trials
			isless(t[1:3], best[1:3]) && (best = t)
		end
		best[1][1] >= breaks[1] && break
		push!(chosen, best[4])
		triplets, breaks = union(triplets, best[4]), best[1]
	end
	chosen
end

homr_note_value(symbols::Vector{HomrToken}, indices::BitSet) = split(symbols[minimum(indices)].rhythm, '_')[2]

"""
	homr_restore_triplets(symbols::Vector{HomrToken}) -> Vector{HomrToken}

`restore_unmarked_triplets`: the symbols of one voice of a page with the triplets read as plain notes restored
([`homr_choose_triplets`](@ref)), for each note value that shows triplets in at least three places of the page.
"""
function homr_restore_triplets(symbols::Vector{HomrToken})
	chosen = [homr_choose_triplets(m, symbols) for m in homr_triplet_measures(symbols)]
	shown = Dict{String, Int}()
	for in_measure in chosen, indices in in_measure
		value = homr_note_value(symbols, indices)
		shown[value] = get(shown, value, 0) + 1
	end
	triplets = BitSet(i for in_measure in chosen for indices in in_measure
		if shown[homr_note_value(symbols, indices)] >= HOMR_MIN_TRIPLETS_ON_A_PAGE for i in indices)
	[i in triplets ? homr_as_triplet(t) : t for (i, t) in enumerate(symbols)]
end
