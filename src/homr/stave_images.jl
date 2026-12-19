# License: AGPL-3.0, with the homr app permission.
#
# Ported from homr (https://github.com/liebharc/homr, commit 59b18cc), Copyright Christian Liebhardt and contributors,
# GNU Affero General Public License 3.0, with the homr app permission (LICENSE_EXCEPTION.md of homr):
# homr/staff_parsing.py (prepare_staff_image and what it calls), staff_dewarping.py, staff_regions.py,
# image_utils.py, point_mapping.py and the coordinate transforms of model.py (Staff.transform_coordinates).
#
# Each stave of a page cut out as homr's Transformer reads it: the band of the page around it, scaled so that it fits
# 1280 by 256 pixels, straightened (the points of a line run along the stave carried to a level line, the image warped
# by an affine map on each triangle between them), cut to the stave, dark blots at its edges whitened, and placed on a
# white canvas of 1280 by 256; with the map that takes a point of the canvas back to the page.

const HOMR_CANVAS_WIDTH = 1280    # default_config.max_width
const HOMR_CANVAS_HEIGHT = 256    # default_config.max_height

# --- Staves moved --------------------------------------------------------------------------------------------------

homr_moved(n::HomrNote, centre::NTuple{2, Float64}) = HomrNote(n.box, centre, n.position, n.stem, n.direction)
homr_moved(b::HomrBarLine, centre::NTuple{2, Float64}) = HomrBarLine(b.box, centre)

"""
`Staff.transform_coordinates`: the stave with each point of its lines taken by `f` ((x, y) to (x, y)), each place at the
mean of its points across, and each symbol's centre taken by `f`.
"""
function homr_transform(s::HomrStave, f)
	grid = map(s.grid) do p
		points = [f((p.x, y)) for y in p.y]
		HomrStavePoint(mean(first, points), [last(q) for q in points], p.angle)
	end
	HomrStave(grid; symbols = HomrStaveSymbol[homr_moved(m, f(m.centre)) for m in s.symbols], grandstaff = s.grandstaff)
end

# --- The band of a stave -------------------------------------------------------------------------------------------

"""
`_calculate_region`: the band of the page around a stave (left, top, right, bottom), cut to whole pixels: two spaces
left and right of it, four above and below, but not beyond the nearest stave above or below of those that overlap it
across (`StaffRegions`).
"""
function homr_region(s::HomrStave, staves::Vector{HomrStave})
	overlaps(o) = !(o.min_x > s.max_x || s.min_x > o.max_x)
	above = [o.max_y for o in staves if o.min_y < s.min_y && overlaps(o)]
	below = [o.min_y for o in staves if o.max_y > s.max_y && overlaps(o)]
	top = max(s.min_y - 4s.unit, isempty(above) ? 0.0 : maximum(above))
	bottom = min(s.max_y + 4s.unit, isempty(below) ? 1e12 : minimum(below))
	(trunc(Int, s.min_x - 2s.unit), trunc(Int, top), trunc(Int, s.max_x + 2s.unit), trunc(Int, bottom))
end

"""
`get_tr_omr_canvas_size`: the size (width, height) an image of `height` by `width` is scaled to on the Transformer's
canvas, as large as fits in 1280 by 256 pixels, its shape kept, cut to whole pixels.
"""
function homr_canvas_size(height::Real, width::Real)
	height / width > HOMR_CANVAS_HEIGHT / HOMR_CANVAS_WIDTH ?
		(trunc(Int, width / height * HOMR_CANVAS_HEIGHT), HOMR_CANVAS_HEIGHT) :
		(HOMR_CANVAS_WIDTH, trunc(Int, height / width * HOMR_CANVAS_WIDTH))
end

"""`_canvas_y_offset`: the rows above an image `height` rows tall set in the middle of the canvas, rounded down."""
homr_canvas_offset(height::Int) = fld(HOMR_CANVAS_HEIGHT - height, 2)

"""`crop_image_and_return_new_top`: the box (left, top, right, bottom) of an image of `width` by `height`, rounded and kept within it; the right and bottom ends left out of the crop."""
function homr_crop_box(width::Int, height::Int, x1::Real, y1::Real, x2::Real, y2::Real)
	limit(v, n) = clamp(round(Int, v), 0, n - 1)
	(limit(min(x1, x2), width), limit(min(y1, y2), height), limit(max(x1, x2), width), limit(max(y1, y2), height))
end

"""
The pixels `rows` by `cols` (from 0) of `image` (rows by columns) scaled to `height` by `width` by bilinear
interpolation, as OpenCV's `resize` (`INTER_LINEAR`) places them, the pixels beyond the image the nearest within.
"""
function homr_resized(image::AbstractMatrix{<:Real}, height::Int, width::Int, rows::AbstractRange{Int} = 0:height - 1,
		cols::AbstractRange{Int} = 0:width - 1)
	h, w = size(image)
	xs = [Seshat.resize_place(c, w, width) for c in cols]
	out = Matrix{Float64}(undef, length(rows), length(cols))
	for (j, (x0, fx)) in enumerate(xs)
		xa, xb = clamp(x0, 0, w - 1) + 1, clamp(x0 + 1, 0, w - 1) + 1
		for (i, r) in enumerate(rows)
			y0, fy = Seshat.resize_place(r, h, height)
			ya, yb = clamp(y0, 0, h - 1) + 1, clamp(y0 + 1, 0, h - 1) + 1
			out[i, j] = (1 - fy) * ((1 - fx) * image[ya, xa] + fx * image[ya, xb]) + fy * ((1 - fx) * image[yb, xa] + fx * image[yb, xb])
		end
	end
	out
end

# --- Straightening -------------------------------------------------------------------------------------------------

"""
`calculate_span_and_optimal_points` and `calculate_dewarp_transformation`: the map that straightens the stave `s` on
`image` (rows by columns, the stave in its pixels). Six lines across the image, every 80 pixels, follow the third line
of the stave as it rises and falls from where it is first measured; each line of more than two points within the image
(10 pixels from its edges) is carried to the level line at its mean height. Each line is held at the left and right
edges, and the top and bottom of the image stay. Nothing when the image is under six rows.
"""
function homr_dewarping(image::AbstractMatrix, s::HomrStave)
	rows, cols = size(image)
	step = trunc(Int, rows / 6)
	step == 0 && return nothing
	first_offset = nothing
	source, target = Vector{NTuple{2, Int}}[], Vector{NTuple{2, Int}}[]
	for y in 2:step:rows - 3
		line = NTuple{2, Int}[]
		for x in 2:80:cols - 1
			point = homr_point_at(s, x)
			point === nothing && continue
			if first_offset === nothing
				first_offset = point.y[3]
				delta = 0
			else
				delta = trunc(Int, point.y[3] - first_offset)
			end
			(10 <= x <= cols - 10 && 10 <= y + delta <= rows - 10) && push!(line, (x, y + delta))
		end
		if length(line) > 2
			level = trunc(Int, mean(last, line))
			push!(source, line)
			push!(target, [(x, level) for (x, _) in line])
		end
	end
	held(lines) = vcat([(0, 0), (cols, 0)], reduce(vcat, [[(0, l[1][2]); l; (cols, l[end][2])] for l in lines]; init = NTuple{2, Int}[]),
		[(0, rows), (cols, rows)])
	PiecewiseAffine(held(source), held(target))
end

# --- Dark blots at the edges ---------------------------------------------------------------------------------------

"""
`remove_black_contours_at_edges_of_image`: each dark region of the image (at most 97) that touches its edge, at least
two spaces (`unit`) wide and tall, and dark over at least half the box around it, made white, as the edge of a page or
of a book beside the stave would be.
"""
function homr_remove_edge_blots!(grey::AbstractMatrix{Float64}, unit::Real)
	dark = map(v -> v > 97 ? 0x00 : 0xff, grey)
	rows, cols = size(grey)
	for contour in opencv_contours(dark; mode = :tree)
		x, y, w, h = bounding_rect(contour)
		(w < 2unit || h < 2unit) && continue
		(x == 0 || y == 0 || x + w == cols || y + h == rows) || continue
		mean(view(dark, y + 1:y + h, x + 1:x + w)) < 127 && continue
		grey[y + 1:y + h, x + 1:x + w] .= 255
	end
	grey
end

# --- The image of a stave ------------------------------------------------------------------------------------------

"""
How a point of a stave's image goes back to the page (`to_page` of `prepare_staff_image`): out of the canvas, scaled
back from the canvas, the second crop undone, the straightening undone, the first crop undone, and the scaling of the
page undone.
"""
struct HomrStaveMapping
	offset::Int
	scale::NTuple{2, Float64}
	second_crop::NTuple{2, Int}
	dewarping::Union{Nothing, PiecewiseAffine}
	first_crop::NTuple{2, Int}
	page_scale::NTuple{2, Float64}
end

"""
	homr_to_page(mapping::HomrStaveMapping, point) -> (x, y)

The place on the page ([`HomrSymbols`](@ref)' pixels, from 0) of the point (x, y) of a stave's image.
"""
function homr_to_page(m::HomrStaveMapping, point::NTuple{2, Real})
	x, y = point[1] / m.scale[1], (point[2] - m.offset) / m.scale[2]
	x, y = x + m.second_crop[1], y + m.second_crop[2]
	m.dewarping === nothing || ((x, y) = unmap_point(m.dewarping, (x, y)))
	((x + m.first_crop[1]) / m.page_scale[1], (y + m.first_crop[2]) / m.page_scale[2])
end

"""
The image of a stave as homr's Transformer reads it (1280 by 256, width by height, as [`read_stave`](@ref) takes it),
the stave in the pixels of that image, and the map back to the page ([`homr_to_page`](@ref)).
"""
struct HomrStaveImage
	image::Matrix{UInt8}
	stave::HomrStave
	mapping::HomrStaveMapping
end

Base.show(io::IO, s::HomrStaveImage) = print(io, "HomrStaveImage(", s.stave.grandstaff ? "a grand staff" : "a stave", ", ",
	length(s.stave.symbols), " symbols, ", s.mapping.dewarping === nothing ? "not straightened" : "straightened", ")")

"""
	homr_stave_image(grey, stave, staves) -> HomrStaveImage

The image of `stave` (one of `staves`, all those of the page) on the grey page `grey` (rows by columns, as
[`HomrSymbols`](@ref) holds it) as homr's `prepare_staff_image` makes it:

- the band of the page around the stave ([`homr_region`](@ref)), and the scale that brings its height to the height it
  takes on the canvas, at most 1280 by 256 pixels, its shape kept;
- the page scaled by bilinear interpolation, and cut to the band with 10 pixels more left and right and 50 above and below;
- the cut straightened ([`homr_dewarping`](@ref)), the pixels it leaves bare a near black (1), then cut to the band;
- dark blots at its edges whitened ([`homr_remove_edge_blots!`](@ref));
- scaled to its size on the canvas and set at the left of a white canvas of 1280 by 256, in the middle of its height.

The values are kept as fractions through these steps and rounded to bytes once, on the canvas.
"""
function homr_stave_image(grey::AbstractMatrix{UInt8}, s::HomrStave, staves::Vector{HomrStave})
	region = homr_region(s, staves)
	dims = homr_canvas_size(region[4] - region[2], region[3] - region[1])
	scaling = dims[2] / (region[4] - region[2])
	rows, cols = size(grey)
	height, width = trunc(Int, rows * scaling), trunc(Int, cols * scaling)
	r = round.(collect(Float64, region) .* scaling)
	x1, y1, x2, y2 = homr_crop_box(width, height, r[1] - 10, r[2] - 50, r[3] + 10, r[4] + 50)
	(x2 > x1 && y2 > y1) || throw(ArgumentError("the band of the stave $(s) lies beyond the page"))
	cut = homr_resized(grey, height, width, y1:y2 - 1, x1:x2 - 1)
	origin = (x1 / scaling, y1 / scaling)
	stave = homr_transform(s, ((x, y),) -> ((x - origin[1]) * scaling, (y - origin[2]) * scaling))
	dewarping = homr_dewarping(cut, stave)
	straight = dewarping === nothing ? cut : warp_piecewise(cut, dewarping; fill = 1)
	a1, b1, a2, b2 = homr_crop_box(size(straight, 2), size(straight, 1), r[1] - x1, r[2] - y1, r[3] - x1, r[4] - y1)
	(a2 > a1 && b2 > b1) || throw(ArgumentError("the band of the stave $(s) is empty"))
	band = homr_remove_edge_blots!(straight[b1 + 1:b2, a1 + 1:a2], stave.unit)
	before = size(band)
	offset = homr_canvas_offset(dims[2])
	canvas = fill(255.0, HOMR_CANVAS_HEIGHT, HOMR_CANVAS_WIDTH)
	canvas[offset + 1:offset + dims[2], 1:dims[1]] .= homr_resized(band, dims[2], dims[1])
	scale = (dims[1] / before[2], dims[2] / before[1])
	to_canvas(p) = begin
		(x, y) = dewarping === nothing ? p : map_point(dewarping, p)
		((x - a1) * scale[1], (y - b1) * scale[2] + offset)
	end
	mapping = HomrStaveMapping(offset, scale, (a1, b1), dewarping, (x1, y1), (width / cols, height / rows))
	image = permutedims(map(v -> round(UInt8, clamp(v, 0, 255)), canvas))
	HomrStaveImage(image, homr_transform(stave, to_canvas), mapping)
end

"""
	homr_stave_images(symbols::HomrSymbols, systems::Vector{HomrSystem}) -> Vector{Vector{HomrStaveImage}}

The image of each stave of each system of a page ([`homr_systems`](@ref)) as homr's Transformer reads it
([`homr_stave_image`](@ref)), from the page in grey as [`homr_symbols`](@ref) holds it: for each system, one for each
of its staves from the top, a grand staff in one image.
"""
function homr_stave_images(s::HomrSymbols, systems::Vector{HomrSystem})
	staves = homr_flatten(systems)
	[[homr_stave_image(s.grey, t, staves) for t in system.staves] for system in systems]
end
