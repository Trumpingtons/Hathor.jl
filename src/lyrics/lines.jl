# The lines of text around the staves of a page, found on its image, and read by a reader of text of Seshat. Hathor's
# own code, under the MIT licence of Hathor.

"""
	TextBand

A line of text found near the staves of a page: its `id`, its box on the image (`left`, `top`, `right`, `bottom`, in
pixels), and the staves it lies between, by their places in the page's `staves` (`above`, the stave over it, and
`below`, the stave under it; 0 for none).
"""
struct TextBand
	id::String
	left::Int
	top::Int
	right::Int
	bottom::Int
	above::Int
	below::Int
end

Base.show(io::IO, b::TextBand) = print(io, "TextBand(", repr(b.id), ", x ", b.left, " to ", b.right, ", y ", b.top, " to ",
	b.bottom, ")")

"""The band as a line of Seshat: a straight baseline a quarter of its height above its bottom, and its box as its boundary."""
function text_line(band::TextBand)
	base = round(Int, band.bottom - (band.bottom - band.top) / 4)
	TextLine(band.id, [(band.left, base), (band.right, base)],
		[(band.left, band.top), (band.right, band.top), (band.right, band.bottom), (band.left, band.bottom)], "")
end

"""
	LineFinder

A finder of the lines of text around the staves of a page for the lyric step: any type with a method of
[`find_text_lines`](@ref). [`StaveBandFinder`](@ref) is one.
"""
abstract type LineFinder end

"""
	find_text_lines(finder::LineFinder, image::Array{UInt8, 3}, page::NotedPage) -> Vector{TextBand}

The lines of text `finder` finds on `image` (Seshat's bytes, bands × width × height) around the staves of `page`.
"""
function find_text_lines end

"""
	StaveBandFinder(; ink = 128, margin = 0.6, min_runs = 12, share = 0.25, min_height = 0.5, max_height = 3.5,
		join = 0.4, above = 0.6, below = 0.4, first_above = false)

Finds lines of text in the bands between the staves of a page: below each stave, from `margin` units under its lowest
line to `margin` units over the top of the next stave of its system, or of the first stave of the next system, or to
the foot of the page; and, with `first_above`, over the first stave of each system as well. A row of the band is a row
of text when, between the ends of its stave, it crosses from white to ink (darker than `ink`) at least `min_runs`
times and at least `share` of the most any row of the band does: letters cross a row many times, a slur, a hairpin or a
stem a few. Runs of such rows less than `join` units apart are one, and each run between `min_height` and `max_height`
units high is a line, grown by `above` units upwards and `below` units downwards for the letters' ascenders and
descenders, within the band, and cut at its first and last inked columns. All lengths are in units of the stave above,
the distance between two of its lines.
"""
Base.@kwdef struct StaveBandFinder <: LineFinder
	ink::Int = 128
	margin::Float64 = 0.6
	min_runs::Int = 12
	share::Float64 = 0.25
	min_height::Float64 = 0.5
	max_height::Float64 = 3.5
	join::Float64 = 0.4
	above::Float64 = 0.6
	below::Float64 = 0.4
	first_above::Bool = false
end

# The grey value of a pixel of Seshat's bytes, (bands, width, height), x and y from 1
grey_at(image::Array{UInt8, 3}, x::Int, y::Int) = size(image, 1) == 1 ? image[1, x, y] :
	UInt8(round(Int, (Int(image[1, x, y]) + Int(image[2, x, y]) + Int(image[3, x, y])) / 3))

function band_lines(f::StaveBandFinder, image::Array{UInt8, 3}, top::Real, bottom::Real, left::Real, right::Real,
		unit::Real, above::Int, below::Int, prefix::String)
	_, width, height = size(image)
	y1, y2 = clamp(round(Int, top) + 1, 1, height), clamp(round(Int, bottom) + 1, 1, height)
	x1, x2 = clamp(round(Int, left) + 1, 1, width), clamp(round(Int, right) + 1, 1, width)
	(y2 - y1 < 2 || x2 - x1 < 2) && return TextBand[]
	runs = zeros(Int, y2 - y1 + 1)
	for (r, y) in enumerate(y1:y2)
		inked = false
		for x in x1:x2
			now = grey_at(image, x, y) < f.ink
			now && !inked && (runs[r] += 1)
			inked = now
		end
	end
	limit = max(f.min_runs, f.share * maximum(runs))
	text = runs .>= limit
	spans = UnitRange{Int}[]
	for r in eachindex(text)
		text[r] || continue
		if !isempty(spans) && r - spans[end].stop <= f.join * unit
			spans[end] = spans[end].start:r
		else
			push!(spans, r:r)
		end
	end
	bands = TextBand[]
	for span in spans
		f.min_height * unit <= length(span) <= f.max_height * unit || continue
		t = clamp(y1 + span.start - 1 - round(Int, f.above * unit), y1, y2)
		b = clamp(y1 + span.stop - 1 + round(Int, f.below * unit), y1, y2)
		columns = [x for x in x1:x2 if any(grey_at(image, x, y) < f.ink for y in (y1 + span.start - 1):(y1 + span.stop - 1))]
		isempty(columns) && continue
		push!(bands, TextBand("$(prefix)-$(length(bands) + 1)", first(columns) - 1, t - 1, last(columns) - 1, b - 1, above, below))
	end
	bands
end

function find_text_lines(f::StaveBandFinder, image::Array{UInt8, 3}, page::NotedPage)
	_, _, height = size(image)
	staves = page.staves
	order = sortperm([(s.system, s.top) for s in staves])
	bands = TextBand[]
	for (n, k) in enumerate(order)
		s = staves[k]
		next = n < length(order) ? order[n + 1] : 0
		bottom = next == 0 ? height - 1 : staves[next].top - f.margin * staves[next].unit
		below = next != 0 && staves[next].system == s.system ? next : 0
		append!(bands, band_lines(f, image, s.bottom + f.margin * s.unit, bottom, s.left, s.right, s.unit, k, below,
			"s$(s.system)-$(s.part)-$(s.staff)-below"))
		if f.first_above && (n == 1 || staves[order[n - 1]].system != s.system)
			append!(bands, band_lines(f, image, max(s.top - 4 * s.unit, 0), s.top - f.margin * s.unit, s.left, s.right,
				s.unit, 0, k, "s$(s.system)-$(s.part)-$(s.staff)-above"))
		end
	end
	bands
end

"""
	ReadBand

A line of text read: its `band`, the `text` read, and for each character of the text, its `left` and `right` on the
image, in pixels, its `confidence`, and whether there is ink in its columns of the band (`inked`).
"""
struct ReadBand
	band::TextBand
	text::String
	characters::Vector{String}
	left::Vector{Float64}
	right::Vector{Float64}
	confidence::Vector{Float64}
	inked::Vector{Bool}
end

Base.show(io::IO, r::ReadBand) = print(io, "ReadBand(", repr(r.band.id), ", ", repr(r.text), ")")

"""
	character_columns(reader, image, band, prediction) -> (left, right)

Where on the image each character of `prediction` lies, from the columns `reader` gives it on its line: for a model of
Tesseract, the columns of the line Tesseract cut out (`Seshat.tesseract_line_box`); for another reader that gives
columns, the columns of the band from its left; for one that gives none, the band's width shared out evenly.
"""
function character_columns(reader::TesseractRecogniser, image::Array{UInt8, 3}, band::TextBand, p::Prediction)
	_, width, height = size(image)
	box = Seshat.tesseract_line_box(text_line(band), width, height)
	(box === nothing || length(p.positions) != length(p.characters)) && return even_columns(band, p)
	origin = box[1] - 1
	Float64[origin + a for (a, _) in p.positions], Float64[origin + b for (_, b) in p.positions]
end

function character_columns(reader, image::Array{UInt8, 3}, band::TextBand, p::Prediction)
	length(p.positions) == length(p.characters) && !isempty(p.positions) || return even_columns(band, p)
	Float64[band.left + a for (a, _) in p.positions], Float64[band.left + b for (_, b) in p.positions]
end

function even_columns(band::TextBand, p::Prediction)
	n = length(p.characters)
	step = (band.right - band.left) / max(n, 1)
	Float64[band.left + (k - 1) * step for k in 1:n], Float64[band.left + k * step for k in 1:n]
end

"""
	narrow_columns(characters, left, right) -> left

The left of each character narrowed to its right less the usual width of a character of its line: a reader trained
with CTC gives a character the steps from the end of the one before it to its own, the blank before it included, so
that the first character of a word reaches back over the space before the word. The usual width is the median distance
between the rights of two characters next to each other in a word.
"""
function narrow_columns(characters::Vector{String}, left::Vector{Float64}, right::Vector{Float64})
	w = character_width(characters, right)
	isnan(w) ? copy(left) : [max(left[k], right[k] - w) for k in eachindex(left)]
end

# The usual width of a character of a line: the median distance between the rights of two characters next to each
# other in a word, NaN when no two are
function character_width(characters::Vector{String}, right::Vector{Float64})
	widths = [right[k] - right[k - 1] for k in 2:length(characters) if !isempty(strip(characters[k])) && !isempty(strip(characters[k - 1]))]
	isempty(widths) ? NaN : median(widths)
end

"""
	read_bands(reader, image, bands; lexicon = :model, ink = 128) -> Vector{ReadBand}

The text of each of `bands` as `reader`, any reader of text of Seshat, reads it ([`recognise`](@ref)), each character
placed on the image ([`character_columns`](@ref), [`narrow_columns`](@ref)) and marked as inked when a pixel of the
columns the reader gives it, before they are narrowed and from half the usual width of a character further left, is
darker than `ink` in the band: a reader can read characters in the white between two words, as Tesseract
does in a long gap. `lexicon` is `recognise`'s; words cut into syllables are seldom in a lexicon, which may then prefer
other readings.
"""
function read_bands(reader, image::Array{UInt8, 3}, bands::Vector{TextBand}; lexicon = :model, ink::Integer = 128)
	isempty(bands) && return ReadBand[]
	_, width, height = size(image)
	predictions = recognise(reader, image, text_line.(bands); lexicon, colours = false)
	map(zip(bands, predictions)) do (band, p)
		characters = [c.text for c in p.characters]
		left, right = character_columns(reader, image, band, p)
		w = character_width(characters, right)
		reach = isnan(w) ? 0.0 : w / 2
		inked = map(eachindex(characters)) do k
			x1, x2 = clamp(round(Int, left[k] - reach) + 1, 1, width), clamp(round(Int, right[k]) + 1, 1, width)
			y1, y2 = clamp(band.top + 1, 1, height), clamp(band.bottom + 1, 1, height)
			any(grey_at(image, x, y) < ink for x in x1:x2, y in y1:y2)
		end
		ReadBand(band, p.text, characters, narrow_columns(characters, left, right), right,
			Float64[c.confidence for c in p.characters], inked)
	end
end
