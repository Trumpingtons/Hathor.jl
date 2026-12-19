# A MusicXML score written as MIDI: its notes as a keyboard would send them, when each starts and stops, how hard it is
# struck and on which channel, from the times of music_xml_timeline and the pitches, ties, tempos and dynamics of the
# same elements.

const MUSIC_XML_STEPS = Dict("C" => 0, "D" => 2, "E" => 4, "F" => 5, "G" => 7, "A" => 9, "B" => 11)

"""The MIDI note number of a MusicXML `pitch`: its step, its alter in semitones (rounded to the nearest) and its octave; middle C (C4) is 60."""
function music_xml_midi_pitch(pitch::EzXML.Node)
	step = MUSIC_XML_STEPS[strip(xml_child_text(pitch, "step"))]
	octave = parse(Int, strip(xml_child_text(pitch, "octave")))
	alter = xml_child_text(pitch, "alter")
	12 * (octave + 1) + step + (alter === nothing ? 0 : round(Int, music_xml_fraction(alter)))
end

"""The MIDI velocity of MusicXML's `dynamics`, a percentage of forte, whose velocity is 90."""
music_xml_velocity(dynamics::AbstractString) = clamp(round(Int, 9 * music_xml_fraction(dynamics) / 10), 1, 127)

"""The value of the sustain pedal (MIDI controller 64) of MusicXML's `damper-pedal`: `yes` (127), `no` (0), or the percentage the pedal is down."""
function music_xml_pedal(value::AbstractString)
	v = strip(value)
	v == "yes" ? 127 : v == "no" ? 0 : clamp(round(Int, 127 * music_xml_fraction(v) / 100), 0, 127)
end

"""The beats of a MusicXML `time` (`3`, or `3+2` for 5) and its beat type, when MIDI can hold them; `nothing` otherwise."""
function music_xml_meter(time::EzXML.Node)
	beats = xml_child_text(time, "beats")
	beat_type = xml_child_text(time, "beat-type")
	(beats === nothing || beat_type === nothing) && return nothing
	counts = tryparse.(Int, split(beats, '+'))
	type = tryparse(Int, strip(beat_type))
	(any(isnothing, counts) || type === nothing || !ispow2(type)) && return nothing
	(sum(counts), type)
end

"""
	music_xml_midi(path; ticks = 960, velocity = 90) -> MIDI.MIDIFile

The MusicXML score `path` (.musicxml, .xml, or compressed .mxl) as a MIDI file of format 1, which `MIDI.writeMIDIFile`
saves: a first track with the score's title, its tempos, time signatures and key signatures, then one track for each
part, named as the part, with its notes.

- When each note starts and how long it lasts come from [`music_xml_timeline`](@ref), in `ticks` to the crotchet; notes
  tied together are one note, from the start of the first to the end of the last.
- A note's pitch is its step, alter and octave, middle C being 60; an alter of a fraction of a semitone is rounded.
- A note is struck with the velocity of its own `dynamics` attribute, or else of the last `sound` element of its part
  with `dynamics` before it, both a percentage of forte, whose velocity is 90; or else with `velocity`. A dynamics mark
  (`pp`, `mf`) without a `sound` changes nothing, as MusicXML leaves its loudness to the program that plays it.
- A part plays on the channel and with the program (instrument) of its `midi-instrument` in the part list, when it has
  one; otherwise on the next channel free, leaving out channel 10, which General MIDI keeps for percussion.
- A tempo is the `tempo` of a `sound` element, in crotchets per minute; a score without one plays at MIDI's 120, and
  a tempo of 0, which asks the player for one, is left out.
- The sustain pedal (MIDI controller 64) goes down and up at each `sound` element with `damper-pedal`: `yes` (127),
  `no` (0), or the percentage the pedal is down. A pedal mark without a `sound` changes nothing.

Left out: grace notes, which MusicXML gives no duration; unpitched notes; and repeats, the bars being played once, in
the order of the file.
"""
function music_xml_midi(path::AbstractString; ticks::Integer = 960, velocity::Integer = 90)
	document = music_xml_document(path)
	timeline = music_xml_timeline(document, path)
	root = EzXML.root(document)
	# The elements of the bars in the order and numbering of the timeline
	elements = [e for p in EzXML.eachelement(root) if EzXML.nodename(p) == "part"
		for m in EzXML.eachelement(p) if EzXML.nodename(m) == "measure" for e in EzXML.eachelement(m)]
	tick(t) = round(Int, t * ticks)

	names, channels, programs = Dict{String, String}(), Dict{String, Int}(), Dict{String, Int}()
	part_list = xml_child(root, "part-list")
	for score_part in (part_list === nothing ? EzXML.Node[] : EzXML.eachelement(part_list))
		EzXML.nodename(score_part) == "score-part" || continue
		id = score_part["id"]
		name = xml_child_text(score_part, "part-name")
		names[id] = name === nothing || isempty(strip(name)) ? id : strip(name)
		instrument = xml_child(score_part, "midi-instrument")
		instrument === nothing && continue
		channel = xml_child_text(instrument, "midi-channel")
		channel === nothing || (channels[id] = parse(Int, strip(channel)) - 1)
		program = xml_child_text(instrument, "midi-program")
		program === nothing || (programs[id] = parse(Int, strip(program)) - 1)
	end
	parts = unique(timeline.part)
	free = [c for c in 0:15 if c != 9 && c ∉ values(channels)]
	for (k, id) in enumerate(filter(id -> !haskey(channels, id), parts))
		channels[id] = isempty(free) ? 0 : free[mod1(k, length(free))]
	end

	tempos = Dict{Int, Rational{Int}}()
	meters, signatures = Tuple{Int, Tuple{Int, Int}}[], Tuple{Int, Tuple{Int, Int}}[]
	notes = Dict(id => MIDI.Note[] for id in parts)
	loudness = Dict(id => Int(velocity) for id in parts)
	pedals = Dict(id => Tuple{Int, Int}[] for id in parts)
	tied = Dict{Tuple{String, Int}, Int}()
	for (i, e) in enumerate(elements)
		id, kind, at = timeline.part[i], timeline.kind[i], tick(timeline.onset[i])
		sound = kind == "sound" ? e : kind == "direction" ? xml_child(e, "sound") : nothing
		if sound !== nothing
			if haskey(sound, "tempo")
				tempo = music_xml_fraction(sound["tempo"])
				tempo > 0 && (tempos[at] = tempo)  # 0 asks the player for a tempo
			end
			haskey(sound, "damper-pedal") && push!(pedals[id], (at, music_xml_pedal(sound["damper-pedal"])))
			haskey(sound, "dynamics") && (loudness[id] = music_xml_velocity(sound["dynamics"]))
		elseif kind == "attributes" && id == first(parts)
			time = xml_child(e, "time")
			meter = time === nothing ? nothing : music_xml_meter(time)
			(meter === nothing || (!isempty(meters) && last(meters)[2] == meter)) || push!(meters, (at, meter))
			key = xml_child(e, "key")
			fifths = key === nothing ? nothing : xml_child_text(key, "fifths")
			if fifths !== nothing
				signature = (parse(Int, strip(fifths)), xml_child_text(key, "mode") == "minor" ? 1 : 0)
				(!isempty(signatures) && last(signatures)[2] == signature) || push!(signatures, (at, signature))
			end
		elseif kind == "note"
			pitch = xml_child(e, "pitch")
			(pitch === nothing || xml_child(e, "grace") !== nothing) && continue
			number = music_xml_midi_pitch(pitch)
			finish = tick(timeline.onset[i] + timeline.duration[i])
			ties = [t["type"] for t in EzXML.eachelement(e) if EzXML.nodename(t) == "tie" && haskey(t, "type")]
			held = get(tied, (id, number), nothing)
			if "stop" in ties && held !== nothing
				note = notes[id][held]
				note.duration = max(note.duration, finish - note.position)
				"start" in ties || delete!(tied, (id, number))
			else
				strike = haskey(e, "dynamics") ? music_xml_velocity(e["dynamics"]) : loudness[id]
				push!(notes[id], MIDI.Note(number, strike, at, finish - at, channels[id]))
				"start" in ties && (tied[(id, number)] = length(notes[id]))
			end
		end
	end

	conductor = MIDI.MIDITrack()
	work = xml_child(root, "work")
	title = work === nothing ? nothing : xml_child_text(work, "work-title")
	title === nothing && (title = xml_child_text(root, "movement-title"))
	title === nothing || isempty(strip(title)) || MIDI.addtrackname!(conductor, String(strip(title)))
	times, events = Int[], MIDI.TrackEvent[]
	for (at, (beats, type)) in meters
		push!(times, at); push!(events, MIDI.TimeSignatureEvent(0, beats, type, 24, 8))
	end
	for (at, (fifths, mode)) in signatures
		# A key's sharps (or, below 0, flats) as the signed byte MIDI keeps them in
		push!(times, at); push!(events, MIDI.KeySignatureEvent(0, mod(fifths, 256), mode))
	end
	for at in sort!(collect(keys(tempos)))
		push!(times, at); push!(events, MIDI.SetTempoEvent(0, round(Int, 60_000_000 / tempos[at])))
	end
	order = sortperm(times)
	MIDI.addevents!(conductor, times[order], events[order])

	tracks = [conductor]
	for id in parts
		track = MIDI.MIDITrack()
		MIDI.addtrackname!(track, get(names, id, id))
		haskey(programs, id) && MIDI.addevent!(track, 0, MIDI.ProgramChangeEvent(0, programs[id]; channel = channels[id]))
		for (at, value) in pedals[id]
			MIDI.addevent!(track, at, MIDI.ControlChangeEvent(0, 64, value; channel = channels[id]))
		end
		played = sort!(filter(note -> note.duration > 0, notes[id]); by = note -> note.position)
		MIDI.addnotes!(track, played)
		push!(tracks, track)
	end
	MIDI.MIDIFile(1, ticks, tracks)
end
