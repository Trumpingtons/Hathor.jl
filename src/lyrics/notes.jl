# The notes of a page placed on its image, for the lyric step: the MusicXML a reader of music writes, with the place of
# each note on the image where the reader knows it. Hathor's own code, under the MIT licence of Hathor; the reader of
# homr below only calls the functions of Hathor's port of homr.

"""
	PageStave

A stave of a page as a reader of music finds it: its `system` (from the top of the page, the first 1), the `part` (the
id of its part in the MusicXML) and the `staff` (its number in the part, 1 for a part of one stave) it is written in,
the `top` and `bottom` of its lines and its `left` and `right` ends on the image, in pixels, and its `unit`, the
distance between two of its lines. A grand staff is two `PageStave`s, staves 1 and 2 of one part.
"""
struct PageStave
	system::Int
	part::String
	staff::Int
	top::Float64
	bottom::Float64
	left::Float64
	right::Float64
	unit::Float64
end

Base.show(io::IO, s::PageStave) = print(io, "PageStave(system ", s.system, ", part ", s.part, " staff ", s.staff, ", y ",
	round(s.top; digits = 1), " to ", round(s.bottom; digits = 1), ", unit ", round(s.unit; digits = 2), ")")

"""
	PageNote

A note or rest of a page's MusicXML: its `index` among the `<note>` elements of its `part`, from 1; the `measure` it is
in (its place in the part, from 1), the `system` of the page that measure is on, its `staff` in the part and its
`voice`; its `onset`, in divisions from the start of its measure; whether it is a `rest`, sounds with the note before it
(`chord`), is a `grace` note, ends a tie (`tied`, so that it goes on sounding the note before and takes no new syllable)
or lies under a slur that began on an earlier note of its voice (`slurred`); and its place on the image, `x` and `y`,
`NaN` when not known.
"""
struct PageNote
	index::Int
	part::String
	measure::Int
	system::Int
	staff::Int
	voice::String
	onset::Int
	rest::Bool
	chord::Bool
	grace::Bool
	tied::Bool
	slurred::Bool
	x::Float64
	y::Float64
end

Base.show(io::IO, n::PageNote) = print(io, "PageNote(", n.part, " #", n.index, ", measure ", n.measure, ", system ", n.system,
	", staff ", n.staff, n.rest ? ", rest" : "", n.chord ? ", chord" : "", n.grace ? ", grace" : "", n.tied ? ", tied" : "",
	n.slurred ? ", slurred" : "", isnan(n.x) ? "" : ", at ($(round(n.x; digits = 1)), $(round(n.y; digits = 1)))", ")")

"""
	NotedPage

A page read by a reader of music ([`read_notes`](@ref)): the path of its `image`, the `music_xml` the reader wrote, its
`staves` and its `notes`, in the order of the MusicXML, part by part.
"""
struct NotedPage
	image::String
	music_xml::String
	staves::Vector{PageStave}
	notes::Vector{PageNote}
end

Base.show(io::IO, p::NotedPage) = print(io, "NotedPage(", repr(basename(p.image)), ", ", length(p.staves), " staves, ",
	count(n -> !n.rest, p.notes), " notes, ", count(n -> !n.rest && !isnan(n.x), p.notes), " placed)")

"""
	NoteReader

A reader of music for the lyric step: any type with a method of [`read_notes`](@ref) that gives a page's MusicXML, its
staves and its notes, placed on the image where the reader knows their places. [`HomrNoteReader`](@ref) is one; a
reader that places no notes can still be one, its syllables then tied to its notes by their order.
"""
abstract type NoteReader end

"""
	read_notes(reader::NoteReader, image::AbstractString) -> NotedPage

The notes of the page at `image` as `reader` reads them.
"""
function read_notes end

# The place of a note in the comment homr's MusicXML gives it (imgpos: x, y)
const IMGPOS = r"imgpos:\s*(?<x>-?[0-9.]+)\s*,\s*(?<y>-?[0-9.]+)"

element_children(node::EzXML.Node, name::AbstractString) = [c for c in EzXML.eachelement(node) if EzXML.nodename(c) == name]
first_child(node::EzXML.Node, name::AbstractString) = (for c in EzXML.eachelement(node); EzXML.nodename(c) == name && return c; end; nothing)
child_number(node::EzXML.Node, name::AbstractString, default::Int) =
	(c = first_child(node, name); c === nothing ? default : parse(Int, strip(EzXML.nodecontent(c))))

"""
	music_xml_page_notes(music_xml::AbstractString) -> Vector{PageNote}

The notes and rests of a partwise MusicXML document, part by part in the order of the file, each with its measure, the
system of the page its measure is on (a new one at each `<print new-system="yes"/>` after the first measure), its
staff, voice and onset in its measure (moved on by durations, `<backup>` and `<forward>`), whether it is a rest, a
chord's note, a grace note, the end of a tie or under a slur begun on an earlier note of its voice, and its place on
the image when a comment in it gives one, as homr's MusicXML does (`imgpos: x, y`), else `NaN`.
"""
function music_xml_page_notes(music_xml::AbstractString)
	doc = EzXML.parsexml(music_xml)
	notes = PageNote[]
	for part in element_children(EzXML.root(doc), "part")
		id = part["id"]
		index, system, open = 0, 1, Dict{String, Int}()
		for (m, measure) in enumerate(element_children(part, "measure"))
			time, last_onset = 0, 0
			for child in EzXML.eachelement(measure)
				name = EzXML.nodename(child)
				if name == "print"
					m > 1 && EzXML.haskey(child, "new-system") && child["new-system"] == "yes" && (system += 1)
				elseif name == "backup"
					time -= child_number(child, "duration", 0)
				elseif name == "forward"
					time += child_number(child, "duration", 0)
				elseif name == "note"
					index += 1
					chord, grace = first_child(child, "chord") !== nothing, first_child(child, "grace") !== nothing
					onset = chord ? last_onset : time
					duration = child_number(child, "duration", 0)
					chord || grace || (time += duration)
					last_onset = onset
					voice = (v = first_child(child, "voice"); v === nothing ? "1" : strip(EzXML.nodecontent(v)))
					staff = child_number(child, "staff", 1)
					tied = any(t -> t["type"] == "stop", element_children(child, "tie"))
					starts = stops = 0
					for notations in element_children(child, "notations")
						tied |= any(t -> t["type"] == "stop", element_children(notations, "tied"))
						for slur in element_children(notations, "slur")
							slur["type"] == "start" && (starts += 1)
							slur["type"] == "stop" && (stops += 1)
						end
					end
					key = "$(staff)/$(voice)"
					slurred = get(open, key, 0) > 0
					open[key] = max(get(open, key, 0) + starts - stops, 0)
					x, y = NaN, NaN
					for c in EzXML.eachnode(child)
						EzXML.iscomment(c) || continue
						found = match(IMGPOS, EzXML.nodecontent(c))
						found === nothing || ((x, y) = (parse(Float64, found[:x]), parse(Float64, found[:y])))
					end
					push!(notes, PageNote(index, id, m, system, staff, voice, onset, first_child(child, "rest") !== nothing,
						chord, grace, tied, slurred, x, y))
				end
			end
		end
	end
	notes
end

"""
	monotone_match(na, nb, cost, skip) -> Vector{Int}

For each of `na` elements of a first sequence, the element of a second of `nb` it is matched to (0 for none), the
matches in the same order in both, at the least total of `cost(i, j)` for each match and `skip` for each element of
either left unmatched: the alignment of
two sequences by dynamic programming, as an edit distance aligns two strings.
"""
function monotone_match(na::Int, nb::Int, cost::Function, skip::Real)
	total = fill(Inf, na + 1, nb + 1)
	step = zeros(Int8, na + 1, nb + 1)
	total[1, 1] = 0.0
	for i in 0:na, j in 0:nb
		(i == 0 && j == 0) && continue
		best, move = Inf, Int8(0)
		if i > 0 && j > 0 && total[i, j] + cost(i, j) < best
			best, move = total[i, j] + cost(i, j), Int8(1)
		end
		if i > 0 && total[i, j + 1] + skip < best
			best, move = total[i, j + 1] + skip, Int8(2)
		end
		if j > 0 && total[i + 1, j] + skip < best
			best, move = total[i + 1, j] + skip, Int8(3)
		end
		total[i + 1, j + 1], step[i + 1, j + 1] = best, move
	end
	matched = zeros(Int, na)
	i, j = na, nb
	while i > 0 || j > 0
		move = step[i + 1, j + 1]
		if move == 1
			matched[i] = j
			i, j = i - 1, j - 1
		elseif move == 2
			i -= 1
		else
			j -= 1
		end
	end
	matched
end

"""
	place_on_heads(notes, heads, unit) -> Vector{PageNote}

The notes of one stave (`notes`) placed on the note heads found on it (`heads`, their centres): the notes grouped into
columns, those sounding at one moment of one measure (a grace note a column of its own); the heads into columns by
their x, a new column where the next head is more than half a `unit` to the right; and the two sequences of columns
matched in order ([`monotone_match`](@ref)), the cost of a match the distance from the place the reader gave the column
to the head column, in units (none when the reader gave none), a column left unmatched costing ten units. Each note of
a matched column takes its column's x and the y of the head nearest to it; a note of an unmatched column keeps its place.
"""
function place_on_heads(notes::Vector{PageNote}, heads::Vector{NTuple{2, Float64}}, unit::Real)
	sounding = [k for k in eachindex(notes) if !notes[k].rest]
	(isempty(sounding) || isempty(heads)) && return copy(notes)
	keys = [(notes[k].measure, notes[k].onset, notes[k].grace ? 0 : 1, notes[k].grace ? notes[k].index : 0) for k in sounding]
	order = sortperm(keys)
	columns = Vector{Vector{Int}}()
	for (n, o) in enumerate(order)
		(n == 1 || keys[o] != keys[order[n - 1]]) ? push!(columns, [sounding[o]]) : push!(columns[end], sounding[o])
	end
	sorted = sort(heads)
	clusters = [[sorted[1]]]
	for h in sorted[2:end]
		h[1] - clusters[end][end][1] > unit / 2 ? push!(clusters, [h]) : push!(clusters[end], h)
	end
	column_x = [(xs = [notes[k].x for k in c if !isnan(notes[k].x)]; isempty(xs) ? NaN : mean(xs)) for c in columns]
	cluster_x = [mean(first.(c)) for c in clusters]
	matched = monotone_match(length(columns), length(clusters),
		(i, j) -> isnan(column_x[i]) ? 0.0 : abs(column_x[i] - cluster_x[j]) / unit, 10.0)
	placed = copy(notes)
	for (i, c) in enumerate(columns)
		j = matched[i]
		j == 0 && continue
		for k in c
			n = notes[k]
			y = isnan(n.y) ? mean(last.(clusters[j])) : last(clusters[j][argmin([abs(h[2] - n.y) for h in clusters[j]])])
			placed[k] = PageNote(n.index, n.part, n.measure, n.system, n.staff, n.voice, n.onset, n.rest, n.chord, n.grace,
				n.tied, n.slurred, cluster_x[j], y)
		end
	end
	placed
end

"""
	HomrNoteReader()

Hathor's port of homr as a reader of music for the lyric step, its networks loaded once: the page read as homr reads it
(its staves, systems and the symbols of each stave, [`homr_read_staves`](@ref)), written as MusicXML
([`homr_music_xml`](@ref)), and each note placed on the note heads homr's segmentation finds on its stave
([`place_on_heads`](@ref)): the place homr's Transformer gives a symbol comes from its attention and can be off by the
space between two notes, while the heads are where the ink is.
"""
struct HomrNoteReader <: NoteReader
	segnet::HomrSegnet
	relations::HomrRelations
	transformer::HomrTransformer
	numbers::ONNXNetwork
end

HomrNoteReader() = HomrNoteReader(load_homr_segnet(), load_homr_relations(), load_homr_transformer(), load_homr_numbers())

Base.show(io::IO, ::HomrNoteReader) = print(io, "HomrNoteReader()")

# The top and bottom, on the photograph, of the lines `first:last` of a stave of homr (5 lines, 10 for a grand staff)
function homr_stave_extent(page::HomrPage, stave::HomrStave, lines::UnitRange{Int})
	top = minimum(p.y[lines.start] for p in stave.grid)
	bottom = maximum(p.y[lines.stop] for p in stave.grid)
	(_, t), (_, b) = homr_to_photo(page, (stave.min_x, top)), homr_to_photo(page, (stave.min_x, bottom))
	(l, _), (r, _) = homr_to_photo(page, (stave.min_x, top)), homr_to_photo(page, (stave.max_x, top))
	t, b, l, r
end

function read_notes(reader::HomrNoteReader, image::AbstractString)
	page = homr_page(image)
	classes = segment_page(reader.segnet, page.grey)
	symbols = homr_symbols(page, classes)
	staves = homr_place_symbols!(homr_staves(symbols), symbols)
	systems = homr_systems(symbols, staves, reader.relations)
	readings = homr_read_staves(reader.transformer, reader.numbers, homr_stave_images(symbols, systems), page)
	music_xml = string(homr_music_xml(homr_voices(readings)))
	notes = music_xml_page_notes(music_xml)
	parts = unique(n.part for n in notes)
	page_staves = PageStave[]
	placed = copy(notes)
	for (s, system) in enumerate(systems)
		# the parts are the staves of each system, from the top, when every system has as many as there are parts
		length(system.staves) == length(parts) || continue
		for (k, stave) in enumerate(system.staves)
			scale = homr_to_photo(page, (0.0, stave.unit))[2] - homr_to_photo(page, (0.0, 0.0))[2]
			heads = [homr_to_photo(page, n.centre) for n in stave.symbols if n isa HomrNote]
			extents = stave.grandstaff ? [homr_stave_extent(page, stave, 1:5), homr_stave_extent(page, stave, 6:10)] :
				[homr_stave_extent(page, stave, 1:5)]
			for (staff, (top, bottom, left, right)) in enumerate(extents)
				push!(page_staves, PageStave(s, parts[k], staff, top, bottom, left, right, scale))
			end
			middle = stave.grandstaff ? (extents[1][2] + extents[2][1]) / 2 : Inf
			for staff in eachindex(extents)
				mine = [h for h in heads if (staff == 1) == (h[2] < middle)]
				which = [i for i in eachindex(notes) if notes[i].part == parts[k] && notes[i].system == s && notes[i].staff == staff]
				placed[which] = place_on_heads(notes[which], mine, scale)
			end
		end
	end
	NotedPage(abspath(image), music_xml, page_staves, placed)
end
