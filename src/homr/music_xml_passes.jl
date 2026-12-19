# License: AGPL-3.0, with the homr app permission.
#
# Ported from homr (https://github.com/liebharc/homr, commit 59b18cc), Copyright Christian Liebhardt and contributors,
# GNU Affero General Public License 3.0, with the homr app permission (LICENSE_EXCEPTION.md of homr):
# homr/music_xml/passes.py, accidentals.py and tuplets.py.
#
# The passes that complete a part once all its symbols are laid out, in this order: stable voices that do not
# overlap, slurs that join a note to the same pitch made ties, the accidentals printed, stems where a stave has two
# voices, the beams completed, and where tuplets start and stop.

# --- Voices --------------------------------------------------------------------------------------------------------

homr_same_event(a::HomrXMLNote, b::HomrXMLNote) = (a.staff, a.start, homr_end(a)) == (b.staff, b.start, homr_end(b))

"""`_rebalance_measure`: stable voices of each stave that do not overlap; the second voice of the Transformer (`upper2`) the second if it can."""
function homr_rebalance_measure!(m::HomrXMLMeasure)
	events = Vector{HomrXMLNote}[]
	for n in homr_notes(m)
		if n.is_chord && !isempty(events) && homr_same_event(events[end][1], n)
			push!(events[end], n)
		else
			push!(events, [n])
		end
	end
	for staff in unique(e[1].staff for e in events)
		active = Tuple{Int, Int}[]   # end and voice
		for event in sort([e for e in events if e[1].staff == staff]; by = e -> (e[1].start, homr_end(e[1])), alg = MergeSort)
			first = event[1]
			filter!(a -> a[1] > first.start, active)
			used = Set(v for (_, v) in active)
			voice = homr_is_second_voice(first) ? 2 : 1
			voice in used && (voice = findfirst(v -> !(v in used), 1:length(used) + 1))
			push!(active, (homr_end(first), voice))
			for n in event
				n.voice = homr_xml_voice(staff, voice - 1)
			end
		end
	end
end

"""`rebalance_voices`: the voices of each measure rebalanced, but those of the measures a multi-measure rest adds."""
homr_rebalance_voices!(part::HomrXMLPart) = foreach(m -> m.is_rest_filler || homr_rebalance_measure!(m), part.measures)

# --- Ties ----------------------------------------------------------------------------------------------------------

function homr_remove_slur!(n::HomrXMLNote, type::String)
	i = findfirst(s -> s.type == type, n.slurs)
	i === nothing ? false : (deleteat!(n.slurs, i); true)
end

"""
`_tie_event`: each slurred note of a chord looks for its own pitch in the next chord of its voice (the Transformer
marks the notehead the curve touches, not the whole chord); a tied chord gets a tie on every held notehead.
"""
function homr_tie_event!(before::Vector{HomrXMLNote}, after::Vector{HomrXMLNote})
	is_tied = false
	for start_note in before
		(start_note.pitch === nothing || !any(s -> s.type == "start", start_note.slurs)) && continue
		for stop_note in after
			(stop_note.pitch === nothing || homr_key(stop_note.pitch) != homr_key(start_note.pitch)) && continue
			any(s -> s.type == "stop", stop_note.slurs) || continue
			homr_remove_slur!(start_note, "start")
			homr_remove_slur!(stop_note, "stop")
			pushfirst!(start_note.ties, "start")
			pushfirst!(stop_note.ties, "stop")
			is_tied = true
			break
		end
	end
	if is_tied && length(before) > 1 && length(after) > 1
		after_by_pitch = Dict(homr_key(n.pitch) => n for n in after if n.pitch !== nothing)
		for start_note in before
			start_note.pitch === nothing && continue
			held = get(after_by_pitch, homr_key(start_note.pitch), nothing)
			(held === nothing || "start" in start_note.ties || "stop" in held.ties) && continue
			pushfirst!(start_note.ties, "start")
			pushfirst!(held.ties, "stop")
		end
	end
end

"""
`convert_ties`: the Transformer learns slurs and ties as one class, so a tie comes as a slur: a slur is a tie when
it joins a chord to the next chord of its own voice and both notes have the same pitch. Ties cross bar lines.
"""
function homr_convert_ties!(part::HomrXMLPart)
	previous = Dict{Tuple{Int, Int}, Vector{HomrXMLNote}}()
	for m in part.measures, event in homr_chords(m)
		key = (event[1].staff, event[1].voice)
		before = get(previous, key, nothing)
		previous[key] = event
		before === nothing || homr_tie_event!(before, event)
	end
end

# --- Accidentals (accidentals.py) ----------------------------------------------------------------------------------

function homr_key_signature_alters(fifths::Int)
	fifths > 0 && return Dict(string(c) => 1 for c in "FCGDAEB"[1:fifths])
	fifths < 0 && return Dict(string(c) => -1 for c in "BEADGCF"[1:-fifths])
	Dict{String, Int}()
end

"""
`_add_measure_accidentals`: an accidental printed where a note's alteration differs from the one in force (the key
signature's, or the last on its stave, step and octave in the measure); two voices on the same note at the same time
share one; a note tied over keeps none, but at the start of a new line.
"""
function homr_add_measure_accidentals!(m::HomrXMLMeasure, key_alters::Dict{String, Int})
	new_line = any(i -> i isa HomrXMLNewSystem, m.items)
	active = Dict{Tuple{Int, String, String}, Int}()
	printed = Set{Tuple{Int, Tuple{Int, String, String}, Int}}()
	# Grace notes share the start of the note they lead to, but sound first
	for n in sort(homr_notes(m); by = n -> (n.start, !n.is_grace), alg = MergeSort)
		(n.pitch === nothing || ("stop" in n.ties && !(new_line && n.start == 0))) && continue
		step = n.pitch.step
		pitch_key = (n.staff, step, n.pitch.octave)
		alter = something(n.pitch.alter, 0)
		if alter != get(active, pitch_key, get(key_alters, step, 0))
			unison = (n.start, pitch_key, alter)
			if n.is_grace || !(unison in printed)
				n.accidental = HOMR_ALTER_TO_ACCIDENTAL[alter]
				n.is_grace || push!(printed, unison)
			end
		end
		active[pitch_key] = alter
	end
end

"""`add_accidentals`: the accidentals printed, from the sounding pitches, which stay as they are."""
function homr_add_accidentals!(part::HomrXMLPart)
	key_alters = Dict{String, Int}()
	for m in part.measures
		for key in (i for i in m.items if i isa HomrXMLKey)
			key_alters = homr_key_signature_alters(key.fifths)
		end
		homr_add_measure_accidentals!(m, key_alters)
	end
end

# --- Stems ---------------------------------------------------------------------------------------------------------

"""`add_stems`: where a stave has two voices in a measure, the first has its stems up, the second down."""
function homr_add_stems!(part::HomrXMLPart)
	for m in part.measures
		notes = [n for n in homr_notes(m) if !homr_is_rest(n)]
		for staff in unique(n.staff for n in notes)
			on_staff = [n for n in notes if n.staff == staff]
			length(unique(homr_is_second_voice(n) for n in on_staff if !isempty(something(n.position, "")))) < 2 && continue
			for n in on_staff
				n.stem = homr_is_second_voice(n) ? "down" : "up"
			end
		end
	end
end

# --- Beams ---------------------------------------------------------------------------------------------------------

"""A chord that can be beamed: its notes, whether they are grace notes, the beam the Transformer read, and its start and end (measure, time)."""
struct HomrBeamEvent
	notes::Vector{HomrXMLNote}
	is_grace::Bool
	state::Union{Nothing, String}
	start::Tuple{Int, Int}
	stop::Tuple{Int, Int}
end

homr_beam_position(e::HomrBeamEvent) = something(e.notes[1].position, "")
homr_beam_staff(e::HomrBeamEvent) = e.notes[1].staff
homr_beam_count(n::HomrXMLNote) = get(HOMR_BEAMS_PER_TYPE, something(n.type, ""), 0)

function homr_beam_events(part::HomrXMLPart)
	events = HomrBeamEvent[]
	for (number, m) in enumerate(part.measures), chord in homr_chords(m)
		first = chord[1]
		(first.position === nothing || homr_is_rest(first)) && continue
		i = findfirst(n -> n.beam_state !== nothing, chord)
		push!(events, HomrBeamEvent(chord, first.is_grace, i === nothing ? nothing : chord[i].beam_state,
			(number, first.start), (number, homr_end(first))))
	end
	sort(events; by = e -> e.start, alg = MergeSort)
end

"""`_cross_staff_group`: the open group on the other stave that the event can go on, when there is one only."""
function homr_cross_staff_group(open::Vector{Pair{Tuple{String, Bool}, Vector{HomrBeamEvent}}}, event::HomrBeamEvent)
	candidates = [key for (key, group) in open if key[2] == event.is_grace && homr_beam_staff(group[1]) != homr_beam_staff(event) &&
		group[end].stop <= event.start]
	length(candidates) == 1 ? candidates[1] : nothing
end

"""
`_join_voice`: a beam is drawn in one voice; a beam across staves belongs to the voice of the stave with most of its
notes (the lower stave on a tie), the notes on the other stave are cross-stave notes.
"""
function homr_join_voice!(group::Vector{HomrBeamEvent})
	staves = [homr_beam_staff(e) for e in group]
	main = maximum(s -> (count(==(s), staves), s), staves)[2]
	voice = group[findfirst(e -> homr_beam_staff(e) == main, group)].notes[1].voice
	for e in group, n in e.notes
		n.voice = voice
	end
end

"""`_write_beams`: the beams of each level of a beamed group, from the note values: begin, continue, end or a hook."""
function homr_write_beams!(notes::Vector{HomrXMLNote})
	counts = homr_beam_count.(notes)
	for (index, n) in enumerate(notes), level in 1:counts[index]
		has_previous = index > 1 && counts[index - 1] >= level
		has_next = index < length(notes) && counts[index + 1] >= level
		beam = has_previous && has_next ? "continue" : has_previous ? "end" : has_next ? "begin" :
			index == 1 ? "forward hook" : "backward hook"
		push!(n.beams, (level, beam))
	end
end

"""
`convert_beams`: the primary beams the Transformer read made whole beams. Groups are formed by the position of the
Transformer, not by voice; rests do not break a group and it can cross a bar line; a beam that goes on on the other
stave joins the open group there. Secondary beams and hooks follow from the note values.
"""
function homr_convert_beams!(part::HomrXMLPart)
	open = Pair{Tuple{String, Bool}, Vector{HomrBeamEvent}}[]
	groups = Vector{HomrBeamEvent}[]
	find(key) = findfirst(p -> p.first == key, open)
	function close(key)
		i = find(key)
		i === nothing && return
		group = open[i].second
		deleteat!(open, i)
		length(group) >= 2 && push!(groups, group)
	end
	for event in homr_beam_events(part)
		key = (homr_beam_position(event), event.is_grace)
		if event.state === nothing || homr_beam_count(event.notes[1]) == 0
			close(key)
			continue
		end
		if event.state == "begin"
			close(key)
		elseif find(key) === nothing
			other = homr_cross_staff_group(open, event)
			if other !== nothing
				push!(open[find(other)].second, event)
				event.state == "end" && close(other)
				continue
			end
		end
		i = find(key)
		i === nothing ? push!(open, key => [event]) : push!(open[i].second, event)
		event.state == "end" && close(key)
	end
	foreach(close, [p.first for p in open])
	for group in groups
		homr_join_voice!(group)
		homr_write_beams!([e.notes[1] for e in group])
	end
end

# --- Tuplets (tuplets.py) ------------------------------------------------------------------------------------------

# A chord of a run of tuplet chords: its notes in the tuplet, and its start and duration in semibreves
const HomrTupletRun = Vector{Tuple{Vector{HomrXMLNote}, Rational{Int}, Rational{Int}}}

"""`_split`: the complete tuplets of a run (first and last chord) and the chords left over, a tuplet ending where `measure` lands on the beat grid."""
function homr_split_run(run::HomrTupletRun, measure)
	tuplets = Tuple{Int, Int}[]
	pending = Int[]
	total = 0 // 1
	for (index, (_, start, duration)) in enumerate(run)
		push!(pending, index)
		total += duration
		if ispow2(denominator(measure(start, total, start + duration)))
			push!(tuplets, (pending[1], index))
			empty!(pending)
			total = 0 // 1
		end
	end
	tuplets, pending
end

"""
`_mark_run`: a run of tuplet chords split into tuplets. A tuplet ends once its notes add up to a duration without a
tuplet (three eighths of a triplet, or a crotchet and an eighth of one), which holds when an earlier note has a wrong
length; when that leaves notes over (a tuplet that starts with a rest in another voice), it ends where it reaches the
beat grid. Notes left over make an incomplete tuplet.
"""
function homr_mark_run!(run::HomrTupletRun)
	by_length = homr_split_run(run, (start, total, stop) -> total)
	by_grid = homr_split_run(run, (start, total, stop) -> stop)
	tuplets, left_over = length(by_length[2]) <= length(by_grid[2]) ? by_length : by_grid
	isempty(left_over) || push!(tuplets, (left_over[1], left_over[end]))
	for (first, last) in tuplets
		foreach(n -> push!(n.tuplets, "start"), run[first][1])
		foreach(n -> push!(n.tuplets, "stop"), run[last][1])
	end
end

"""
`mark_tuplets`: where tuplets start and stop in each voice. A tuplet ends with the chord that ends on the beat grid
again; counting by time, not by notes, keeps a voice in step whose tuplet begins with a rest in another voice.
"""
function homr_mark_tuplets!(part::HomrXMLPart)
	whole = 4 * part.divisions
	whole <= 0 && return
	for m in part.measures
		chords = [c for c in homr_chords(m) if !c[1].is_grace]
		for voice in unique(c[1].voice for c in chords)
			run = HomrTupletRun()
			run_format = nothing
			for chord in sort([c for c in chords if c[1].voice == voice]; by = c -> c[1].start, alg = MergeSort)
				tuplet = [n for n in chord if n.time_modification !== nothing]
				format = isempty(tuplet) ? nothing : tuplet[1].time_modification
				if format != run_format && !isempty(run)
					homr_mark_run!(run)
					run = HomrTupletRun()
				end
				run_format = format
				isempty(tuplet) || push!(run, (tuplet, chord[1].start // whole, something(tuplet[1].duration, 0) // whole))
			end
			isempty(run) || homr_mark_run!(run)
		end
	end
end

"""The passes, in homr's order (`PASSES`)."""
const HOMR_PASSES = (homr_rebalance_voices!, homr_convert_ties!, homr_add_accidentals!, homr_add_stems!, homr_convert_beams!,
	homr_mark_tuplets!)

"""
`shorten_measure_rests_in_pickup`: a part with nothing in its first measure gets a rest that fills it; when another
part has a shorter first measure, it is a pickup and the rest is as short. A first measure without notes or rests
gets such a rest too.
"""
function homr_shorten_measure_rests_in_pickup!(parts::Vector{HomrXMLPart})
	any(p -> isempty(p.measures) || p.divisions <= 0, parts) && return
	played = [homr_end(p.measures[1]) // p.divisions for p in parts if any(n -> !homr_is_rest(n), homr_notes(p.measures[1]))]
	isempty(played) && return
	pickup = maximum(played)
	for part in parts
		m = part.measures[1]
		duration = max(1, trunc(Int, pickup * part.divisions))
		notes = homr_notes(m)
		if isempty(notes)
			for staff in (part.has_two_staves ? (1, 2) : (1,))
				push!(m.items, HomrXMLNote(staff, staff == 1 ? 1 : 5; is_measure_rest = true, duration))
			end
			continue
		end
		if all(n -> n.is_measure_rest, notes) && homr_end(m) // part.divisions > pickup
			foreach(n -> n.duration = duration, notes)
		end
	end
end
