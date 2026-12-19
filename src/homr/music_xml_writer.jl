# License: AGPL-3.0, with the homr app permission.
#
# Ported from homr (https://github.com/liebharc/homr, commit 59b18cc), Copyright Christian Liebhardt and contributors,
# GNU Affero General Public License 3.0, with the homr app permission (LICENSE_EXCEPTION.md of homr):
# homr/music_xml/writer.py and music_xml_generator.py.
#
# homr's model of a score written as MusicXML 4.0 (with EzXML), in the order of its schema: each measure one voice
# after the other, as readers of MusicXML expect, with a backup to the start of the measure before the next and a
# forward over gaps; and the score of a page from its voices, one part for each.

"""Adds the element `tag` to `parent`, with `text` when it is given and the `attributes`; the element."""
function xml_element!(parent::EzXML.Node, tag::AbstractString, text = nothing, attributes::Pair...)
	e = text === nothing ? EzXML.addelement!(parent, tag) : EzXML.addelement!(parent, tag, string(text))
	for (k, v) in attributes
		e[k] = string(v)
	end
	e
end

# --- Notes ---------------------------------------------------------------------------------------------------------

function homr_write_notations!(parent::EzXML.Node, n::HomrXMLNote)
	parts = (n.ties, n.slurs, n.tuplets, n.ornaments, n.articulations, n.direct)
	!any(!isempty, parts) && !n.has_tremolo && return
	xml = xml_element!(parent, "notations")
	foreach(t -> xml_element!(xml, "tied", nothing, "type" => t), n.ties)
	for s in n.slurs
		s.number === nothing || s.number == 0 ? xml_element!(xml, "slur", nothing, "type" => s.type) :
			xml_element!(xml, "slur", nothing, "type" => s.type, "number" => s.number)
	end
	foreach(t -> xml_element!(xml, "tuplet", nothing, "type" => t), n.tuplets)
	if !isempty(n.ornaments) || n.has_tremolo
		ornaments = xml_element!(xml, "ornaments")
		foreach(tag -> xml_element!(ornaments, tag), n.ornaments)
		n.has_tremolo && xml_element!(ornaments, "tremolo", 3, "type" => "single")
	end
	if !isempty(n.articulations)
		articulations = xml_element!(xml, "articulations")
		foreach(tag -> xml_element!(articulations, tag), n.articulations)
	end
	foreach(tag -> xml_element!(xml, tag), n.direct)
end

function homr_write_note!(parent::EzXML.Node, n::HomrXMLNote)
	xml = xml_element!(parent, "note")
	n.is_grace && xml_element!(xml, "grace")
	n.is_chord && xml_element!(xml, "chord")
	if n.pitch === nothing
		n.is_measure_rest ? xml_element!(xml, "rest", nothing, "measure" => "yes") : xml_element!(xml, "rest")
	else
		pitch = xml_element!(xml, "pitch")
		xml_element!(pitch, "step", n.pitch.step)
		n.pitch.alter === nothing || xml_element!(pitch, "alter", n.pitch.alter)
		xml_element!(pitch, "octave", n.pitch.octave)
	end
	n.duration === nothing || xml_element!(xml, "duration", n.duration)
	foreach(t -> xml_element!(xml, "tie", nothing, "type" => t), n.ties)
	xml_element!(xml, "voice", n.voice)
	n.type === nothing || xml_element!(xml, "type", n.type)
	foreach(_ -> xml_element!(xml, "dot"), 1:n.dots)
	n.accidental === nothing || xml_element!(xml, "accidental", n.accidental)
	if n.time_modification !== nothing
		modification = xml_element!(xml, "time-modification")
		xml_element!(modification, "actual-notes", n.time_modification[1])
		xml_element!(modification, "normal-notes", n.time_modification[2])
	end
	n.stem === nothing || xml_element!(xml, "stem", n.stem)
	xml_element!(xml, "staff", n.staff)
	foreach(((number, beam),) -> xml_element!(xml, "beam", beam, "number" => number), n.beams)
	homr_write_notations!(xml, n)
	n.image_position === nothing ||
		EzXML.link!(xml, EzXML.CommentNode(" imgpos: $(n.image_position[1]), $(n.image_position[2]) "))
end

# --- Attributes and directions -------------------------------------------------------------------------------------

"""`_attributes`: attributes at one time in one `<attributes>`, the divisions and staves first in the first measure."""
function homr_write_attributes!(parent::EzXML.Node, items::Vector{HomrXMLItem}, header)
	xml = xml_element!(parent, "attributes")
	header === nothing || xml_element!(xml, "divisions", header[1])
	for key in (i for i in items if i isa HomrXMLKey)
		k = key.staff === nothing ? xml_element!(xml, "key") : xml_element!(xml, "key", nothing, "number" => key.staff)
		xml_element!(k, "fifths", key.fifths)
	end
	for time in (i for i in items if i isa HomrXMLTime)
		t = xml_element!(xml, "time")
		xml_element!(t, "beats", time.beats)
		xml_element!(t, "beat-type", time.beat_type)
	end
	if header !== nothing && header[2]
		xml_element!(xml, "staves", 2)
		xml_element!(xml, "part-symbol", "brace")
	end
	for clef in sort([i for i in items if i isa HomrXMLClef]; by = c -> c.staff, alg = MergeSort)
		c = xml_element!(xml, "clef", nothing, "number" => clef.staff)
		xml_element!(c, "sign", clef.sign)
		xml_element!(c, "line", clef.line)
		clef.octave_change == 0 || xml_element!(c, "clef-octave-change", clef.octave_change)
	end
	for details in (i for i in items if i isa HomrXMLStaffDetails)
		xml_element!(xml, "staff-details", nothing, "number" => details.staff, "print-object" => details.print_object ? "yes" : "no")
	end
	for rest in (i for i in items if i isa HomrXMLMultipleRest)
		xml_element!(xml_element!(xml, "measure-style"), "multiple-rest", rest.measures)
	end
end

function homr_write_item!(parent::EzXML.Node, d::HomrXMLDynamics)
	direction = xml_element!(parent, "direction", nothing, "placement" => "below")
	xml = xml_element!(xml_element!(direction, "direction-type"), "dynamics")
	foreach(((tag, text),) -> xml_element!(xml, tag, text), d.marks)
	xml_element!(direction, "staff", d.staff)
end

function homr_write_item!(parent::EzXML.Node, s::HomrXMLOctaveShift)
	direction = xml_element!(parent, "direction", nothing, "placement" => s.placement)
	xml_element!(xml_element!(direction, "direction-type"), "octave-shift", nothing, "type" => s.type, "size" => 8, "number" => s.staff)
	xml_element!(direction, "staff", s.staff)
end

function homr_write_item!(parent::EzXML.Node, m::HomrXMLMetronome)
	direction = xml_element!(parent, "direction")
	xml = xml_element!(xml_element!(direction, "direction-type"), "metronome")
	xml_element!(xml, "beat-unit", "quarter")
	xml_element!(xml, "per-minute", m.per_minute)
	xml_element!(direction, "sound", nothing, "tempo" => m.tempo)
end

"""`_barline`: a bar line with at most one style, ending and repeat each, the last of each kind."""
function homr_write_barline!(parent::EzXML.Node, b::HomrXMLBarline)
	xml = xml_element!(parent, "barline", nothing, "location" => b.location)
	last_of(T) = (i = findlast(c -> c isa T, b.children); i === nothing ? nothing : b.children[i])
	style, ending, repeat = last_of(HomrXMLBarStyle), last_of(HomrXMLEnding), last_of(HomrXMLRepeat)
	style === nothing || xml_element!(xml, "bar-style", style.style)
	ending === nothing || xml_element!(xml, "ending", nothing, "type" => ending.type, "number" => ending.number)
	repeat === nothing || xml_element!(xml, "repeat", nothing, "direction" => repeat.direction)
end

# --- Measures ------------------------------------------------------------------------------------------------------

"""
`_voices`: the items of a measure in the order to write them, one list for each voice (its voice numbers the
part's; a voice of a beam across staves has notes on both): the notes, then directions with the first voice of their
stave and attributes with the first voice; each by time, what is not a note before the notes at its time.
"""
function homr_measure_voices(m::HomrXMLMeasure)
	notes = sort(homr_notes(m); by = n -> n.voice, alg = MergeSort)
	voices = Vector{HomrXMLItem}[HomrXMLItem[n for n in notes if n.voice == v] for v in unique(n.voice for n in notes)]
	isempty(voices) && push!(voices, HomrXMLItem[])
	first_on_staff = Dict{Int, Int}()
	for (index, voice) in enumerate(voices), n in voice
		get!(first_on_staff, n.staff, index)
	end
	for item in m.items
		if item isa HomrXMLDynamics || item isa HomrXMLOctaveShift
			push!(voices[get(first_on_staff, item.staff, 1)], item)
		elseif item isa HomrXMLAttribute || item isa HomrXMLMetronome
			push!(voices[1], item)
		end
	end
	# Stable: grace notes stay before their note, chord notes after their first note
	[sort(v; by = i -> i isa HomrXMLNote ? (i.start, 1) : (homr_time(i), 0), alg = MergeSort) for v in voices]
end

"""`_MeasureWriter`: where the writer is in its measure, and the divisions and staves still to write in the first `<attributes>`."""
mutable struct HomrMeasureWriter
	xml::EzXML.Node
	cursor::Int
	header::Union{Nothing, Tuple{Int, Bool}}
end

function homr_move_to!(w::HomrMeasureWriter, time::Int)
	if time < w.cursor
		xml_element!(xml_element!(w.xml, "backup"), "duration", w.cursor - time)
	elseif time > w.cursor
		xml_element!(xml_element!(w.xml, "forward"), "duration", time - w.cursor)
	end
	w.cursor = time
end

function homr_write_items!(w::HomrMeasureWriter, items::Vector{HomrXMLItem})
	item = items[1]
	if item isa HomrXMLNote
		if !item.is_chord
			homr_move_to!(w, item.start)
			w.cursor = homr_end(item)
		end
		homr_write_note!(w.xml, item)
		return
	end
	homr_move_to!(w, homr_time(item))
	if item isa HomrXMLAttribute
		homr_write_attributes!(w.xml, items, w.header)
		w.header = nothing
	else
		homr_write_item!(w.xml, item)
	end
end

function homr_write_measure!(w::HomrMeasureWriter, m::HomrXMLMeasure)
	for item in m.items
		item isa HomrXMLNewSystem && xml_element!(w.xml, "print", nothing, "new-system" => "yes")
	end
	barlines = HomrXMLBarline[i for i in m.items if i isa HomrXMLBarline]
	foreach(b -> b.location == "left" && homr_write_barline!(w.xml, b), barlines)
	for voice in homr_measure_voices(m)
		homr_move_to!(w, 0)
		# Attributes at the same time are one <attributes>
		k = 1
		while k <= length(voice)
			group = HomrXMLItem[voice[k]]
			if voice[k] isa HomrXMLAttribute
				while k + length(group) <= length(voice) && voice[k + length(group)] isa HomrXMLAttribute &&
						homr_time(voice[k + length(group)]) == homr_time(voice[k])
					push!(group, voice[k + length(group)])
				end
			end
			homr_write_items!(w, group)
			k += length(group)
		end
	end
	right = [b for b in barlines if b.location != "left"]
	isempty(right) || homr_move_to!(w, max(w.cursor, homr_end(m)))   # a bar line ends the measure
	foreach(b -> homr_write_barline!(w.xml, b), right)
end

"""`write_part`: a part as `<part>`, its divisions and staves in the first measure's first `<attributes>`."""
function homr_write_part!(parent::EzXML.Node, part::HomrXMLPart)
	xml = xml_element!(parent, "part", nothing, "id" => part.id)
	for (index, m) in enumerate(part.measures)
		w = HomrMeasureWriter(xml_element!(xml, "measure", nothing, "number" => m.number), 0, nothing)
		index == 1 && (w.header = (part.divisions, part.has_two_staves))
		homr_write_measure!(w, m)
	end
end

# --- The score (music_xml_generator.py) ----------------------------------------------------------------------------

"""`_part_metadata`: a part of two staves is a piano, one of one stave a voice: name, instrument, sound and MIDI program."""
homr_part_metadata(has_two_staves::Bool) = has_two_staves ? ("Piano", "Piano", "keyboard.piano", 1) : ("Voice", "Voice", "voice", 54)

function homr_write_part_list!(parent::EzXML.Node, parts::Vector{HomrXMLPart})
	list = xml_element!(parent, "part-list")
	for (index, part) in enumerate(parts)
		name, instrument, sound, program = homr_part_metadata(part.has_two_staves)
		score_part = xml_element!(list, "score-part", nothing, "id" => part.id)
		xml_element!(score_part, "part-name", name)
		score_instrument = xml_element!(score_part, "score-instrument", nothing, "id" => part.id * "-I1")
		xml_element!(score_instrument, "instrument-name", instrument)
		xml_element!(score_instrument, "instrument-sound", sound)
		midi = xml_element!(score_part, "midi-instrument", nothing, "id" => part.id * "-I1")
		xml_element!(midi, "midi-channel", index)
		xml_element!(midi, "midi-program", program)
		xml_element!(midi, "volume", 100)
		xml_element!(midi, "pan", 0)
	end
end

"""
	homr_parts_with_lower_staff(pages) -> Vector{Bool}

`parts_with_lower_staff`: for each part, whether one of the pages (each a list of voices, [`homr_voices`](@ref)) has a
lower stave in it.
"""
function homr_parts_with_lower_staff(pages::Vector{Vector{Vector{HomrToken}}})
	lower = fill(false, maximum(length, pages; init = 0))
	for page in pages, (index, voice) in enumerate(page)
		lower[index] |= any(t -> homr_is_lower(t.position), voice)
	end
	lower
end

"""
	homr_music_xml(voices; title = "", large_page = false, metronome = nothing, tempo = nothing,
		inherited_times = nothing, lower_staves = nothing) -> EzXML.Document

`generate_xml`: the score of a page as MusicXML 4.0, from its voices ([`homr_voices`](@ref)), one part for each: a
piano for a voice of two staves, a voice for one of one stave. Each voice is laid out into measures and completed by
homr's passes: stable voices, ties, accidentals, stems, beams and tuplets. Each note keeps its place on the photograph
in a comment (`imgpos: x, y`).

`metronome` (and `tempo`, when it differs) gives the first part a metronome mark. For a page that goes on a score,
`inherited_times` gives, for each part, the time signature in force at the end of the previous page
([`homr_last_time_signatures`](@ref)), which a part that does not start with a time signature goes on in; and
`lower_staves` whether a page of the score has a lower stave in that part, which the part then has on this page too,
hidden where the page has none.
"""
function homr_music_xml(voices::Vector{Vector{HomrToken}}; title::AbstractString = "", large_page::Bool = false,
		metronome::Union{Nothing, Integer} = nothing, tempo::Union{Nothing, Integer} = nothing, inherited_times = nothing,
		lower_staves = nothing)
	doc = EzXML.XMLDocument()
	root = EzXML.ElementNode("score-partwise")
	EzXML.setroot!(doc, root)
	root["version"] = "4.0"
	xml_element!(xml_element!(root, "work"), "work-title", title)
	xml_element!(xml_element!(xml_element!(root, "identification"), "encoding"), "software", "Hathor")
	defaults = xml_element!(root, "defaults")
	if large_page
		layout = xml_element!(defaults, "page-layout")
		xml_element!(layout, "page-height", 300)
		xml_element!(layout, "page-width", 110)
	end
	in_score = something(lower_staves, Bool[])
	parts = [HomrXMLPart("P$(index)", lower || (index <= length(in_score) && in_score[index]))
		for (index, lower) in enumerate(homr_parts_with_lower_staff([voices]))]
	homr_write_part_list!(root, parts)
	mark = metronome === nothing || metronome == 0 ? nothing : HomrXMLMetronome(metronome, something(tempo, metronome), 0)
	for (index, (part, voice)) in enumerate(zip(parts, voices))
		inherited = inherited_times !== nothing && index <= length(inherited_times) ? inherited_times[index] : nothing
		homr_build!(HomrPartBuilder(voice, part, index == 1 ? mark : nothing, inherited))
		foreach(complete -> complete(part), HOMR_PASSES)
	end
	homr_shorten_measure_rests_in_pickup!(parts)
	foreach(part -> homr_write_part!(root, part), parts)
	doc
end

"""
	homr_last_time_signatures(doc::EzXML.Document) -> Vector{Union{Nothing, NTuple{2, String}}}

`last_time_signatures`: the last time signature (beats, beat type) of each part of a score, to go on with it on the
next page.
"""
function homr_last_time_signatures(doc::EzXML.Document)
	map(EzXML.findall("//part", doc)) do part
		times = EzXML.findall(".//time", part)
		isempty(times) && return nothing
		text(name) = (n = EzXML.findfirst(name, times[end]); n === nothing ? "" : EzXML.nodecontent(n))
		(text("beats"), text("beat-type"))
	end
end

"""
	write_homr_music_xml(path, voices; kwargs...) -> path

The score of a page ([`homr_music_xml`](@ref)) written to the MusicXML file `path`.
"""
function write_homr_music_xml(path::AbstractString, voices::Vector{Vector{HomrToken}}; kwargs...)
	open(io -> EzXML.prettyprint(io, homr_music_xml(voices; kwargs...)), path, "w")
	path
end
