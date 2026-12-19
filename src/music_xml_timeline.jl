# When each element of a MusicXML score happens: the score stays the file it is, and only the times, which a running
# sum over the whole file gives, are computed here. Everything else (pitches, beams, slurs, dynamics, lyrics) is read
# from the file itself, by the element's number, with XPath (EzXML, or DuckDB's webbed extension).

"""A decimal number of MusicXML (divisions, durations), as an exact fraction."""
function music_xml_fraction(text::AbstractString)
	s = strip(text)
	point = findfirst('.', s)
	point === nothing && return parse(Int, s) // 1
	parse(Int, s[1:point - 1] * s[point + 1:end]) // 10^(lastindex(s) - point)
end

"""The document of the MusicXML score `path`: a plain file (.musicxml, .xml), or the root file of a compressed .mxl."""
function music_xml_document(path::AbstractString)
	lowercase(last(splitext(path))) == ".mxl" || return EzXML.readxml(path)
	files = zip_files(read(path), path)
	container = get(files, "META-INF/container.xml", nothing)
	container === nothing && throw(ArgumentError("$(path) has no META-INF/container.xml: it is not a compressed MusicXML score."))
	rootfile = findfirst("//*[local-name()='rootfile']", EzXML.parsexml(String(container)))
	rootfile === nothing && throw(ArgumentError("The container.xml of $(path) names no root file."))
	name = rootfile["full-path"]
	haskey(files, name) || throw(ArgumentError("$(path) has no $(name), the root file its container.xml names."))
	EzXML.parsexml(String(files[name]))
end

function xml_child(node::EzXML.Node, tag::AbstractString)
	for e in EzXML.eachelement(node)
		EzXML.nodename(e) == tag && return e
	end
	nothing
end

function xml_child_text(node::EzXML.Node, tag::AbstractString)
	e = xml_child(node, tag)
	e === nothing ? nothing : EzXML.nodecontent(e)
end

"""
	music_xml_timeline(path) -> NamedTuple of columns

When each element of the bars (MusicXML's measures) of the MusicXML score `path` (.musicxml, .xml, or compressed .mxl) happens, one row
for each, in a Tables.jl table:

- `element`: the element's number, counting every child of every bar of every part in the order of the file, from 1,
  as the XPath `//part/measure/*` finds them; the element's other content is read from the file by this number;
- `part`: the part's id, as `P1`; `measure`: the bar's number, as printed (an upbeat is often `0`);
- `kind`: the element's name (`note`, `backup`, `forward`, `direction`, `attributes`, `barline`, ...);
- `onset`: when the element happens, from the start of the part, in crotchets, as an exact fraction;
- `duration`: how long it lasts, in crotchets: a note's length (0 for a grace note), the time a `backup` moves back or
  a `forward` on, and 0 for everything else.

The elements are placed in time as MusicXML places them: a note moves the time on by its duration, unless it is a chord
note, which starts with the note before it; `backup` moves the time back and `forward` on; `divisions` gives the units
of the durations from where it appears; each bar starts where the one before it ended, at the furthest time any of
its voices reached. Only scores in partwise form (score-partwise, which nearly every program writes) are read.
"""
music_xml_timeline(path::AbstractString) = music_xml_timeline(music_xml_document(path), path)

"""The timeline of a MusicXML `document` already read, `path` naming it in errors."""
function music_xml_timeline(document::EzXML.Document, path::AbstractString)
	root = EzXML.root(document)
	name = EzXML.nodename(root)
	name == "score-partwise" || throw(ArgumentError(name == "score-timewise" ?
		"$(path) is a score-timewise score: only score-partwise scores are read." : "$(path) is not a MusicXML score: its root is <$(name)>."))
	part, measure, kind = String[], String[], String[]
	onset, duration = Rational{Int}[], Rational{Int}[]
	for p in EzXML.eachelement(root)
		EzXML.nodename(p) == "part" || continue
		id = p["id"]
		divisions = 1 // 1
		start = 0 // 1
		for m in EzXML.eachelement(p)
			EzXML.nodename(m) == "measure" || continue
			number = haskey(m, "number") ? m["number"] : ""
			now, finish, previous = start, start, start
			for e in EzXML.eachelement(m)
				tag = EzXML.nodename(e)
				text = xml_child_text(e, "duration")
				length_of = text === nothing ? 0 // 1 : music_xml_fraction(text) / divisions
				at = now
				if tag == "attributes"
					d = xml_child_text(e, "divisions")
					d === nothing || (divisions = music_xml_fraction(d))
					length_of = 0 // 1
				elseif tag == "backup"
					now -= length_of
				elseif tag == "forward"
					now += length_of
				elseif tag == "note"
					if xml_child(e, "grace") !== nothing
						length_of = 0 // 1
					end
					if xml_child(e, "chord") !== nothing
						at = previous
					else
						previous = now
						now += length_of
					end
				else
					length_of = 0 // 1
				end
				finish = max(finish, now)
				push!(part, id); push!(measure, number); push!(kind, tag); push!(onset, at); push!(duration, length_of)
			end
			start = finish
		end
	end
	(; element = collect(1:length(part)), part, measure, kind, onset, duration)
end
