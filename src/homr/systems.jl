# License: AGPL-3.0, with the homr app permission.
#
# Ported from homr (https://github.com/liebharc/homr, commit 59b18cc), Copyright Christian Liebhardt and contributors,
# GNU Affero General Public License 3.0, with the homr app permission (LICENSE_EXCEPTION.md of homr):
# homr/staff_relations.py, system_repair.py, bar_line_detection.py (add_bar_lines_to_staffs), note_detection.py
# (add_notes_to_staffs and the splitting of clumps of noteheads) and the staff classes of model.py (Staff.merge,
# Staff.split, Staff.get_at, StaffPoint.find_position_in_unit_sizes, MultiStaff).
#
# homr model weights by the homr contributors, https://github.com/liebharc/homr, licensed under CC BY-SA 4.0.
#
# The staves of a page grouped into systems: the bar lines and notes placed on the staves; staves that are pieces of
# one stave joined, as a small network sees the end of one and the start of the next; staves above one another joined
# into systems and grand staffs, as a second network sees their left margin, where braces, brackets and the bar line
# that starts a system are; and the systems repaired towards the layout most of them share.

const HOMR_LEDGER_LINES = 4            # constants.max_number_of_ledger_lines
const HOMR_POSITION_TOLERANCE = 50     # constants.staff_position_tolerance
const HOMR_NOTEHEAD_RATIO = 1.285714   # constants.NOTEHEAD_SIZE_RATIO, width over height

# --- The symbols on a stave ----------------------------------------------------------------------------------------

"""A note on a stave (`Note`): its notehead, its centre, its place on the stave in half spaces (`position`), and its stem, `:up` or `:down`, if any."""
struct HomrNote <: HomrStaveSymbol
	box::HomrBox
	centre::NTuple{2, Float64}
	position::Int
	stem::Union{HomrBox, Nothing}
	direction::Union{Symbol, Nothing}
end

"""A bar line on a stave (`BarLine`): its box, and its centre, on the middle line of the stave."""
struct HomrBarLine <: HomrStaveSymbol
	box::HomrBox
	centre::NTuple{2, Float64}
end

Base.show(io::IO, n::HomrNote) = print(io, "HomrNote(at (", round(n.centre[1]; digits = 1), ", ", round(n.centre[2]; digits = 1),
	"), position ", n.position, n.direction === nothing ? "" : ", stem $(n.direction)", ")")
Base.show(io::IO, b::HomrBarLine) = print(io, "HomrBarLine(at (", round(b.centre[1]; digits = 1), ", ", round(b.centre[2]; digits = 1), "))")

"""`Staff.get_at`: the place of the stave nearest to `x` across, the first of equally near ones; nothing if it is more than 50 pixels away."""
function homr_point_at(s::HomrStave, x::Real)
	point = argmin(p -> abs(p.x - x), s.grid)
	abs(point.x - x) > HOMR_POSITION_TOLERANCE ? nothing : point
end

"""`Staff.is_on_staff_zone`: whether the centre of `b` lies on the stave, or within four ledger lines above or below it."""
function homr_on_stave(s::HomrStave, b::HomrBox)
	point = homr_point_at(s, b.centre[1])
	point === nothing && return false
	tolerance = HOMR_LEDGER_LINES * s.unit
	point.y[1] - tolerance <= b.centre[2] <= point.y[end] + tolerance
end

"""
`StaffPoint.find_position_in_unit_sizes`: the place of the centre of `b` on the stave at `point`, in half spaces from
below the bottom line: the nearest line, and the half spaces from it, rounded.
"""
function homr_position(point::HomrStavePoint, b::HomrBox)
	k = argmin(abs.(point.y .- b.centre[2]))
	steps = round(Int, 2 * (point.y[k] - b.centre[2]) / point.unit)
	2 * (length(point.y) - k + 1) + steps - 1
end

"""
`add_bar_lines_to_staffs`: each bar line on each stave it reaches from the top line to the bottom one, half a space
spared at each end, at its middle across and on the middle line of the stave; a bar line through a whole system is on
each of its staves.
"""
function homr_add_bar_lines!(staves::Vector{HomrStave}, bar_lines::Vector{HomrBox})
	for line in bar_lines
		corners = Seshat.box_points((line.centre, line.size, line.angle))
		x = mean(first, corners)
		top, bottom = extrema(last, corners)
		for s in staves
			point = homr_point_at(s, x)
			point === nothing && continue
			unit = (point.y[end] - point.y[1]) / (length(point.y) - 1)
			if top <= point.y[1] + 0.5unit && bottom >= point.y[end] - 0.5unit
				push!(s.symbols, HomrBarLine(line, (x, (point.y[1] + point.y[end]) / 2)))
			end
		end
	end
	staves
end

"""
`adjust_bbox`: the box (left, top, right, bottom) cut to the rows of the notehead mask in it, a pixel spared above and
below; the box itself where the mask is empty. The box is taken within the page.
"""
function homr_fit_height(box::NTuple{4, Int}, mask::AbstractMatrix{UInt8})
	x1, y1, x2, y2 = box
	rows, cols = size(mask)
	ys = [r - 1 for r in max(y1, 0) + 1:min(y2, rows) for c in max(x1, 0) + 1:min(x2, cols) if mask[r, c] > 0]
	isempty(ys) ? box : (x1, minimum(ys) - 1, x2, maximum(ys) + 1)
end

"""
`check_bbox_size`: the boxes of the noteheads in `box`: halved across while it is nearer two noteheads wide than one
(each half cut to its rows of the mask), and each box cut in height into as many noteheads as it is tall, a notehead
being a space (`unit`) tall and 1.285714 spaces wide.
"""
function homr_split_box(box::NTuple{4, Int}, mask::AbstractMatrix{UInt8}, unit::Real)
	x1, y1, x2, y2 = box
	w, h = x2 - x1, y2 - y1
	cx = round(Int, (x1 + x2) / 2)
	note_w, note_h = HOMR_NOTEHEAD_RATIO * unit, unit
	found = NTuple{4, Int}[]
	if abs(w - note_w) > abs(w - 2note_w)
		for half in ((x1, y1, cx, y2), (cx, y1, x2, y2))
			append!(found, homr_split_box(homr_fit_height(half, mask), mask, unit))
		end
	end
	isempty(found) || return reduce(vcat, [homr_split_box(b, mask, unit) for b in found]; init = NTuple{4, Int}[])
	n = round(Int, h / note_h)
	n > 0 || return found
	step = fld(h, n)
	[(x1, y1 + i * step, x2, y1 + (i + 1) * step) for i in 0:n - 1]
end

"""
`split_clumps_of_noteheads`: a notehead that the segmentation ran together with others, split into one for each box
of [`homr_split_box`](@ref) (an ellipse filling the box, level), each with the stem of the clump; the notehead itself
when it holds one.
"""
function homr_split_clump(n::HomrNotehead, mask::AbstractMatrix{UInt8}, s::HomrStave)
	b = n.notehead
	box = (trunc(Int, b.centre[1] - b.size[1] / 2), trunc(Int, b.centre[2] - b.size[2] / 2),
		trunc(Int, b.centre[1] + b.size[1] / 2), trunc(Int, b.centre[2] + b.size[2] / 2))
	boxes = homr_split_box(box, mask, s.unit)
	length(boxes) <= 1 && return [n]
	map(boxes) do (x1, y1, x2, y2)
		centre = (Float64(round(Int, (x1 + x2) / 2)), Float64(round(Int, (y1 + y2) / 2)))
		HomrNotehead(homr_ellipse((centre, (Float64(x2 - x1), Float64(y2 - y1)), 0.0), b.contour), n.stem, n.direction)
	end
end

"""
`add_notes_to_staffs`: each notehead on each stave whose zone holds it ([`homr_on_stave`](@ref)), at least half a
space wide and tall, its clumps split ([`homr_split_clump`](@ref)) and each notehead kept that is half a space to three
spaces wide and half a space to two tall, placed on the stave at its position.
"""
function homr_add_notes!(staves::Vector{HomrStave}, noteheads::Vector{HomrNotehead}, mask::AbstractMatrix{UInt8})
	for s in staves, chunk in noteheads
		homr_on_stave(s, chunk.notehead) || continue
		centre = chunk.notehead.centre
		point = homr_point_at(s, centre[1])
		point === nothing && continue
		(chunk.notehead.size[1] < 0.5point.unit || chunk.notehead.size[2] < 0.5point.unit) && continue
		for n in homr_split_clump(chunk, mask, s)
			point = homr_point_at(s, centre[1])
			point === nothing && continue
			w, h = n.notehead.size
			(0.5point.unit <= w <= 3point.unit && 0.5point.unit <= h <= 2point.unit) || continue
			push!(s.symbols, HomrNote(n.notehead, n.notehead.centre, homr_position(point, n.notehead), n.stem, n.direction))
		end
	end
	staves
end

"""
	homr_place_symbols!(staves, symbols::HomrSymbols) -> staves

The bar lines and notes of a page ([`homr_symbols`](@ref)) placed on its staves ([`homr_staves`](@ref)), as homr's
`detect_single_staffs` places them: each bar line on each stave it crosses from top to bottom, each notehead on each
stave it lies on or within four ledger lines of, clumps of noteheads split, at its position in half spaces.
"""
homr_place_symbols!(staves::Vector{HomrStave}, s::HomrSymbols) =
	homr_add_notes!(homr_add_bar_lines!(staves, s.bar_lines), s.noteheads, s.noteheads_mask)

# --- Staves joined and split ---------------------------------------------------------------------------------------

"""`StaffPoint.merge`: two places at the same `x` (rounded), their lines together from the top, their angles averaged."""
homr_merge(p::HomrStavePoint, q::HomrStavePoint) = HomrStavePoint(p.x, sort(vcat(p.y, q.y)), (p.angle + q.angle) / 2)

"""`Staff.merge`: a grand staff of two staves, at the places across that both have (their `x` rounded), with the symbols of both."""
function homr_merge(a::HomrStave, b::HomrStave)
	pa, pb = Dict(round(Int, p.x) => p for p in a.grid), Dict(round(Int, p.x) => p for p in b.grid)
	grid = [homr_merge(pa[x], pb[x]) for x in sort(collect(intersect(keys(pa), keys(pb))))]
	HomrStave(grid; symbols = vcat(a.symbols, b.symbols), grandstaff = true)
end

"""
`Staff.split`: a grand staff taken apart into its upper and lower stave, at its places of ten lines, each symbol on the
stave on its side of the median middle between them; nothing if it has no place of ten lines.
"""
function homr_split(s::HomrStave)
	grid = [p for p in s.grid if length(p.y) == 10]
	isempty(grid) && return nothing
	upper = HomrStave([HomrStavePoint(p.x, p.y[1:5], p.angle) for p in grid])
	lower = HomrStave([HomrStavePoint(p.x, p.y[6:10], p.angle) for p in grid])
	boundary = median([(p.y[5] + p.y[6]) / 2 for p in grid])
	for symbol in s.symbols
		push!(symbol.centre[2] < boundary ? upper.symbols : lower.symbols, symbol)
	end
	upper, lower
end

"""
A system of a page (`MultiStaff`): its staves from the top, each a stave or a grand staff, and whether the network that
groups them is sure that they belong together (`certain`).
"""
struct HomrSystem
	staves::Vector{HomrStave}
	certain::Bool
	HomrSystem(staves::AbstractVector, certain::Bool = false) = new(sort(collect(HomrStave, staves); by = s -> s.min_y, alg = MergeSort), certain)
end

Base.show(io::IO, s::HomrSystem) = print(io, "HomrSystem(", join([t.grandstaff ? "grand staff" : "stave" for t in s.staves], ", "),
	s.certain ? ", certain" : "", ")")

# --- What the networks see -----------------------------------------------------------------------------------------

const HOMR_PIXELS_PER_UNIT = 4      # pixels between two lines of a stave in the crops
const HOMR_MARGIN_UNITS = 10        # spaces of the crop left of the staves
const HOMR_START_UNITS = 14         # spaces of the crop from the left end of the staves
const HOMR_STAFF_ROWS = 16          # rows of a stave in a crop
const HOMR_OUTER_ROWS = 12          # rows above and below, three spaces
const HOMR_GAP_ROWS = 40            # rows between the two staves
const HOMR_CERTAIN = 0.9            # the probability above which the network is sure two staves are of one system
const HOMR_END_UNITS = 16           # spaces of the crop at the end of the left stave and at the start of the right one
const HOMR_GAP_COLUMNS = 64         # columns between them

"""
The mean of the pixels of `image` under each pixel of it scaled to `rows` by `cols`, the pixels it covers in part
counted by the share of them it covers: OpenCV's `resize` by `INTER_AREA` when it makes an image smaller.
"""
function homr_area_scale(image::AbstractMatrix, rows::Int, cols::Int)
	across = Seshat.lept_area_weights(size(image, 2), cols)
	down = Seshat.lept_area_weights(size(image, 1), rows)
	wide = zeros(Float64, size(image, 1), cols)
	for (j, (start, weights)) in enumerate(across)
		for (k, w) in enumerate(weights), i in axes(image, 1)
			wide[i, j] += w * image[i, start + k - 1]
		end
		wide[:, j] ./= sum(weights)
	end
	out = zeros(Float64, rows, cols)
	for (i, (start, weights)) in enumerate(down)
		for (k, w) in enumerate(weights)
			@views out[i, :] .+= w .* wide[start + k - 1, :]
		end
		out[i, :] ./= sum(weights)
	end
	out
end

"""
`page_channels`: the page and four of its masks as channels in [0, 1] (rows, columns, channels), scaled down by the
mean of each area to 4 pixels between the lines of a stave of `unit` (not scaled up when they are closer): the page in
grey turned negative, the stave lines, the other symbols, the stems and rests, the clefs and keys; and the scale.
"""
function homr_page_channels(s::HomrSymbols, unit::Real)
	scale = min(1.0, HOMR_PIXELS_PER_UNIT / unit)
	rows, cols = size(s.grey)
	r, c = max(1, round(Int, rows * scale)), max(1, round(Int, cols * scale))
	page = Array{Float32}(undef, r, c, 5)
	for (k, layer) in enumerate((map(v -> 0xff - v, s.grey), s.staff, s.symbols, s.stems_rests, s.clefs_keys_mask))
		full = k == 1 ? 1.0 : 255.0       # the masks are 1 where a pixel is of their class
		page[:, :, k] .= Float32.(homr_area_scale(layer, r, c) .* (full / 255))
	end
	page, scale
end

"""
`cv2.remap` by bilinear interpolation with a border of 0: the channels of `page` at (`x`, `y`), pixels counted from 0
across and down, into `out`; the pixels around it beyond the page taken as 0.
"""
function homr_sample!(out::AbstractVector{Float32}, page::Array{Float32, 3}, x::Real, y::Real)
	rows, cols, n = size(page)
	x0, y0 = floor(Int, x), floor(Int, y)
	fx, fy = x - x0, y - y0
	fill!(out, 0f0)
	for (dy, wy) in ((0, 1 - fy), (1, fy)), (dx, wx) in ((0, 1 - fx), (1, fx))
		r, c = y0 + dy + 1, x0 + dx + 1
		(1 <= r <= rows && 1 <= c <= cols) || continue
		w = Float32(wx * wy)
		for k in 1:n
			out[k] += w * page[r, c, k]
		end
	end
	out
end

"""
A crop of the page (columns, rows, channels), as the networks take it: at each column `xs[j]` of the page, its rows at
the heights `ys[:, j]`, both in pixels of the page, read from the scaled channels `page`.
"""
function homr_crop(page::Array{Float32, 3}, scale::Real, xs::AbstractVector{<:Real}, ys::AbstractMatrix{<:Real})
	h, w = size(ys)
	crop = Array{Float32}(undef, w, h, size(page, 3))
	v = Vector{Float32}(undef, size(page, 3))
	for j in 1:w, i in 1:h
		homr_sample!(v, page, xs[j] * scale, ys[i, j] * scale)
		@views crop[j, i, :] .= v
	end
	crop
end

"""`np.interp`: the value at `x` of the line through the points (`xs`, `ys`), `xs` rising, held at its ends beyond them."""
function homr_interp(xs::AbstractVector{<:Real}, ys::AbstractVector{<:Real}, x::Real)
	x <= xs[1] && return Float64(ys[1])
	x >= xs[end] && return Float64(ys[end])
	k = searchsortedlast(xs, x)
	ys[k] + (x - xs[k]) / (xs[k + 1] - xs[k]) * (ys[k + 1] - ys[k])
end

"""`_line_at`: the height of line `k` of the stave (from the top; `-1` the bottom one) at `x`, held beyond its ends."""
function homr_stave_line(s::HomrStave, k::Int, x::Real)
	ys = [k > 0 ? p.y[k] : p.y[end + 1 + k] for p in s.grid]
	homr_interp([p.x for p in s.grid], ys, x)
end

"""
The heights of the rows of a crop at each column `x`, from anchors (row => height) taken in each column: the rows
between two anchors spread evenly between their heights; `ys` one height for each column at each anchor.
"""
function homr_rows(anchor_rows::AbstractVector{Int}, ys::Vector{Vector{Float64}})
	columns = length(ys[1])
	rows = Matrix{Float64}(undef, anchor_rows[end], columns)
	for a in 1:length(anchor_rows) - 1, i in anchor_rows[a]:anchor_rows[a + 1] - 1, j in 1:columns
		share = (i - anchor_rows[a]) / (anchor_rows[a + 1] - anchor_rows[a])
		rows[i + 1, j] = ys[a][j] + share * (ys[a + 1][j] - ys[a][j])
	end
	rows
end

"""
`pair_crop`: the left margin and the start of two staves one above the other, 96 by 96 pixels at 4 pixels a space:
from 10 spaces left of the staves to 14 spaces into them, and from 3 spaces above the upper stave to 3 below the lower,
its rows following their lines.
"""
function homr_pair_crop(page::Array{Float32, 3}, scale::Real, upper::HomrStave, lower::HomrStave)
	unit = (upper.unit + lower.unit) / 2
	left = min(upper.min_x, lower.min_x)
	width = (HOMR_MARGIN_UNITS + HOMR_START_UNITS) * HOMR_PIXELS_PER_UNIT
	xs = [left + (j / HOMR_PIXELS_PER_UNIT - HOMR_MARGIN_UNITS) * unit for j in 0:width - 1]
	line(s, k) = [homr_stave_line(s, k, x) for x in xs]
	upper_top, upper_bottom, lower_top, lower_bottom = line(upper, 1), line(upper, -1), line(lower, 1), line(lower, -1)
	anchors = cumsum([0, HOMR_OUTER_ROWS, HOMR_STAFF_ROWS, HOMR_GAP_ROWS, HOMR_STAFF_ROWS, HOMR_OUTER_ROWS])
	ys = [upper_top .- 3unit, upper_top, upper_bottom, lower_top, lower_bottom, lower_bottom .+ 3unit]
	homr_crop(page, scale, xs, homr_rows(anchors, ys))
end

"""`overlaps_horizontally`: whether two staves share more than three tenths of the narrower one's width across."""
homr_overlap_across(a::HomrStave, b::HomrStave) =
	min(a.max_x, b.max_x) - max(a.min_x, b.min_x) > 0.3 * min(a.max_x - a.min_x, b.max_x - b.min_x)

"""`vertical_pairs`: each stave, from the top, with the nearest stave below it of those it overlaps across."""
function homr_vertical_pairs(staves::Vector{HomrStave})
	order = sortperm([s.min_y for s in staves]; alg = MergeSort)
	pairs = NTuple{2, Int}[]
	for (position, i) in enumerate(order)
		below = [j for j in order[position + 1:end] if homr_overlap_across(staves[i], staves[j]) && staves[j].min_y > staves[i].min_y]
		isempty(below) || push!(pairs, (i, below[argmin([staves[j].min_y for j in below])]))
	end
	pairs
end

"""`_center_at`: the height of the middle of the stave at `x`, beyond its ends along the line fitted to its last 20 spaces."""
function homr_centre_at(s::HomrStave, x::Real)
	xs = Float64[p.x for p in s.grid]
	ys = [(p.y[1] + p.y[end]) / 2 for p in s.grid]
	(xs[1] <= x <= xs[end] || length(xs) < 2) && return homr_interp(xs, ys, x)
	reach = 20 * s.unit
	near = x > xs[end] ? findall(>=(xs[end] - reach), xs) : findall(<=(xs[1] + reach), xs)
	length(near) < 2 && (near = x > xs[end] ? (length(xs) - 1:length(xs)) : (1:2))
	nx, ny = xs[near], ys[near]
	mx, my = mean(nx), mean(ny)
	slope = sum((nx .- mx) .* (ny .- my)) / sum((nx .- mx) .^ 2)
	my + slope * (x - mx)
end

"""`_offset`: how far the middle of the right stave lies below the left one's, both carried to the middle of the gap between them."""
function homr_offset(left::HomrStave, right::HomrStave)
	middle = (left.max_x + right.min_x) / 2
	homr_centre_at(right, middle) - homr_centre_at(left, middle)
end

"""`is_same_row`: whether `right` starts and ends right of where `left` does, its middle within four spaces of `left`'s."""
function homr_same_row(left::HomrStave, right::HomrStave)
	(right.min_x <= left.min_x || right.max_x <= left.max_x) && return false
	abs(homr_offset(left, right)) < 4 * (left.unit + right.unit) / 2
end

"""`horizontal_pairs`: each stave with the stave right of it in the same row that starts first."""
function homr_horizontal_pairs(staves::Vector{HomrStave})
	pairs = NTuple{2, Int}[]
	for (i, left) in enumerate(staves)
		right = [j for (j, s) in enumerate(staves) if j != i && homr_same_row(left, s)]
		isempty(right) || push!(pairs, (i, right[argmin([staves[j].min_x for j in right])]))
	end
	pairs
end

"""
`horizontal_crop`: the end of the left stave, the gap and the start of the right one, 192 by 40 pixels: 16 spaces of
each stave at 4 pixels a space and the gap in 64 columns, its rows following the left stave's lines, then the right
one's, blending from one to the other across the gap, from 3 spaces above the top line to 3 below the bottom one.
"""
function homr_horizontal_crop(page::Array{Float32, 3}, scale::Real, left::HomrStave, right::HomrStave)
	unit = (left.unit + right.unit) / 2
	columns = HOMR_END_UNITS * HOMR_PIXELS_PER_UNIT
	share = (0:columns - 1) ./ columns
	xs = vcat(left.max_x .+ (share .- 1) .* (HOMR_END_UNITS * unit), collect(range(left.max_x, right.min_x; length = HOMR_GAP_COLUMNS)),
		right.min_x .+ share .* (HOMR_END_UNITS * unit))
	blend = vcat(zeros(columns), collect(range(0, 1; length = HOMR_GAP_COLUMNS)), ones(columns))
	tops = [(1 - b) * homr_stave_line(left, 1, x) + b * homr_stave_line(right, 1, x) for (x, b) in zip(xs, blend)]
	bottoms = [(1 - b) * homr_stave_line(left, -1, x) + b * homr_stave_line(right, -1, x) for (x, b) in zip(xs, blend)]
	anchors = cumsum([0, HOMR_OUTER_ROWS, HOMR_STAFF_ROWS, HOMR_OUTER_ROWS])
	homr_crop(page, scale, xs, homr_rows(anchors, [tops .- 3unit, tops, bottoms, bottoms .+ 3unit]))
end

"""
`horizontal_pair_features`: what the network that joins pieces of a stave is told of a pair besides its crop: the
offset of their middles in spaces, the gap between them in tens of spaces, the logarithm of the ratio of their spaces,
and the width of each in hundreds of spaces.
"""
function homr_pair_features(left::HomrStave, right::HomrStave)
	unit = (left.unit + right.unit) / 2
	Float32[homr_offset(left, right) / unit, (right.min_x - left.max_x) / unit / 10, log(left.unit / right.unit),
		(left.max_x - left.min_x) / unit / 100, (right.max_x - right.min_x) / unit / 100]
end

# --- The networks --------------------------------------------------------------------------------------------------

"""
A network of homr that says how two staves relate (`StaffRelationModel`): four blocks of two convolutions of 3 by 3,
each with a ReLU, and a max-pooling of 2 by 2; a convolution of 1 by 1; and two fully connected layers, a ReLU between
them, to the scores of its classes. The network that joins pieces of a stave is also given five numbers of the pair
([`homr_pair_features`](@ref)) after its convolutions.
"""
struct HomrRelationNet
	convs::Vector{HomrConv}
	reduce::HomrConv
	hidden::Matrix{Float32}
	hidden_bias::Vector{Float32}
	output::Matrix{Float32}
	output_bias::Vector{Float32}
end

Base.show(io::IO, n::HomrRelationNet) = print(io, "HomrRelationNet(", length(n.output_bias), " classes)")

function homr_relation_net(path::AbstractString)
	t = onnx_tensors(path)
	nodes = Seshat.read_onnx(path).nodes
	function conv(node)
		stride, pad = node.ints["strides"], node.ints["pads"]
		allequal(stride) && allequal(pad) || error("A convolution of $(path) has strides $(stride) and pads $(pad).")
		HomrConv(Array{Float32}(t[node.inputs[2]]), vec(Array{Float32}(t[node.inputs[3]])), first(stride), first(pad))
	end
	convs = [conv(n) for n in nodes if n.op == "Conv"]
	length(convs) == 9 || error("$(path) has $(length(convs)) convolutions, not the 9 of homr's networks of staff relations.")
	for n in nodes
		n.op == "MaxPool" || continue
		(n.ints["kernel_shape"] == [2, 2] && n.ints["strides"] == [2, 2] && all(==(0), get(n.ints, "pads", [0]))) ||
			error("A max-pooling of $(path) is not of 2 by 2.")
	end
	gemms = [n for n in nodes if n.op == "Gemm"]
	(length(gemms) == 2 && all(g -> get(g.ints, "transB", [0]) == [1], gemms)) ||
		error("$(path) has not the two fully connected layers of homr's networks of staff relations.")
	tensor(g, k) = Array{Float32}(t[g.inputs[k]])
	HomrRelationNet(convs[1:8], convs[9], tensor(gemms[1], 2), vec(tensor(gemms[1], 3)), tensor(gemms[2], 2), vec(tensor(gemms[2], 3)))
end

"""
`StaffRelationModel.predict`: the probabilities of the classes (classes, pairs) of each crop of `crops` (columns,
rows, channels, pairs), the softmax of the network's scores; with `features` (5, pairs), the numbers of each pair.
"""
function homr_probabilities(net::HomrRelationNet, crops::Array{Float32, 4}, features::Union{Nothing, Matrix{Float32}} = nothing)
	size(crops, 4) == 0 && return zeros(Float32, length(net.output_bias), 0)
	x = crops
	for k in 1:2:8
		x = NNlib.maxpool(NNlib.relu.(net.convs[k + 1](NNlib.relu.(net.convs[k](x)))), (2, 2))
	end
	x = reshape(net.reduce(x), :, size(crops, 4))
	features === nothing || (x = vcat(x, features))
	hidden = NNlib.relu.(net.hidden' * x .+ net.hidden_bias)
	scores = net.output' * hidden .+ net.output_bias
	e = exp.(scores .- maximum(scores; dims = 1))
	e ./ sum(e; dims = 1)
end

"""The two networks of homr's staff relations: `vertical`, of staves one above the other; `horizontal`, of pieces of a stave."""
struct HomrRelations
	vertical::HomrRelationNet
	horizontal::HomrRelationNet
end

Base.show(io::IO, ::HomrRelations) = print(io, "HomrRelations(staff_relations_pdmx2 and staff_pieces_h1)")

"""
	load_homr_relations(folder = joinpath(models_folder(), "homr")) -> HomrRelations

homr's two networks of staff relations, from their ONNX files in `folder`, downloaded the first time
([`download_homr`](@ref)): the one that says whether two staves one above the other are of separate systems, of the
same system or a grand staff, and the one that says whether two staves side by side are pieces of one stave.
"""
function load_homr_relations(folder::AbstractString = joinpath(models_folder(), "homr"))
	download_homr([:staff_relations, :staff_pieces]; folder)
	HomrRelations(homr_relation_net(joinpath(folder, HOMR_MODELS[:staff_relations].file)),
		homr_relation_net(joinpath(folder, HOMR_MODELS[:staff_pieces].file)))
end

# --- Staves grouped ------------------------------------------------------------------------------------------------

const HOMR_SEPARATE, HOMR_SAME_SYSTEM, HOMR_GRAND_STAFF = 1, 2, 3
const HOMR_SAME_STAFF = 2

"""`join_pieces`: one stave of two pieces in a row, the left one's places kept where they overlap, the symbols of both."""
homr_join(left::HomrStave, right::HomrStave) =
	HomrStave(vcat(left.grid, [p for p in right.grid if p.x > left.max_x]); symbols = vcat(left.symbols, right.symbols))

"""
`join_pieces_with_model`: the staves side by side that the network sees as pieces of one stave (a probability above
one half) joined, from the left, each chain of pieces into one stave; the staves from the top.
"""
function homr_join_pieces(s::HomrSymbols, staves::Vector{HomrStave}, net::HomrRelationNet)
	pairs = homr_horizontal_pairs(staves)
	isempty(pairs) && return staves
	page, scale = homr_page_channels(s, median([t.unit for t in staves]))
	crops = cat([homr_horizontal_crop(page, scale, staves[i], staves[j]) for (i, j) in pairs]...; dims = 4)
	features = reduce(hcat, [homr_pair_features(staves[i], staves[j]) for (i, j) in pairs])
	p = homr_probabilities(net, crops, features)
	right_of = Dict(i => j for (k, (i, j)) in enumerate(pairs) if p[HOMR_SAME_STAFF, k] > 0.5)
	used = Set{Int}()
	result = HomrStave[]
	for i in sortperm([t.min_x for t in staves]; alg = MergeSort)
		i in used && continue
		push!(used, i)
		stave, j = staves[i], i
		while haskey(right_of, j) && !(right_of[j] in used)
			j = right_of[j]
			push!(used, j)
			stave = homr_join(stave, staves[j])
		end
		push!(result, stave)
	end
	sort(result; by = t -> t.min_y, alg = MergeSort)
end

"""`page_inputs`: the pairs of staves one above the other ([`homr_vertical_pairs`](@ref)) and their crops (columns, rows, channels, pairs)."""
function homr_vertical_inputs(s::HomrSymbols, staves::Vector{HomrStave})
	pairs = homr_vertical_pairs(staves)
	isempty(pairs) && return (pairs, zeros(Float32, 96, 96, 5, 0))
	page, scale = homr_page_channels(s, median([t.unit for t in staves]))
	pairs, cat([homr_pair_crop(page, scale, staves[i], staves[j]) for (i, j) in pairs]...; dims = 4)
end

"""
`_select_grand_staffs`: the pairs that form grand staffs, those whose likeliest class is a grand staff and that are
not separate (below one half), the surest first, each stave in one at most.
"""
function homr_grand_staff_pairs(pairs::Vector{NTuple{2, Int}}, p::AbstractMatrix)
	candidates = [k for k in eachindex(pairs) if p[HOMR_GRAND_STAFF, k] == maximum(p[:, k]) && p[HOMR_SEPARATE, k] < 0.5]
	used = Set{Int}()
	selected = Int[]
	for k in sort(candidates; by = k -> -p[HOMR_GRAND_STAFF, k], alg = MergeSort)
		(pairs[k][1] in used || pairs[k][2] in used) && continue
		push!(used, pairs[k]...)
		push!(selected, k)
	end
	selected
end

"""
`_merge_grand_staff`: the grand staff of two staves, at the places across both have ([`homr_merge`](@ref)); where they
share fewer than two, the lower stave's lines measured at the upper one's places within the lower one's extent; the
upper stave itself when there are none.
"""
function homr_merge_grand_staff(upper::HomrStave, lower::HomrStave)
	length(intersect(Set(round(Int, p.x) for p in upper.grid), Set(round(Int, p.x) for p in lower.grid))) >= 2 && return homr_merge(upper, lower)
	points = [p for p in upper.grid if lower.min_x <= p.x <= lower.max_x]
	isempty(points) && return upper
	lines = length(lower.grid[1].y)
	resampled = HomrStave([HomrStavePoint(p.x, [homr_stave_line(lower, k, p.x) for k in 1:lines], p.angle) for p in points];
		symbols = lower.symbols)
	homr_merge(HomrStave(points; symbols = upper.symbols), resampled)
end

"""
`group_staffs`: the staves of each pair the network does not see as separate (below one half) in one system, the pairs
it sees as grand staffs merged; a system of several staves certain when, for none of its pairs, the probability of
being separate is above a tenth. The systems from the top.
"""
function homr_group(staves::Vector{HomrStave}, pairs::Vector{NTuple{2, Int}}, p::AbstractMatrix)
	system_of = collect(eachindex(staves))
	function root(i)
		while system_of[i] != i
			i = system_of[i]
		end
		i
	end
	for (k, (i, j)) in enumerate(pairs)
		p[HOMR_SEPARATE, k] < 0.5 && (system_of[root(j)] = root(i))
	end
	grand = Dict(pairs[k][1] => pairs[k][2] for k in homr_grand_staff_pairs(pairs, p))
	lower = Set(values(grand))
	roots = Int[]
	systems = Dict{Int, Vector{HomrStave}}()
	for (i, stave) in enumerate(staves)
		i in lower && continue
		haskey(grand, i) && (stave = homr_merge_grand_staff(stave, staves[grand[i]]))
		r = root(i)
		haskey(systems, r) || (push!(roots, r); systems[r] = HomrStave[])
		push!(systems[r], stave)
	end
	uncertain = Set(root(i) for (k, (i, j)) in enumerate(pairs) if root(i) == root(j) && p[HOMR_SEPARATE, k] > 1 - HOMR_CERTAIN)
	result = [HomrSystem(systems[r], length(systems[r]) > 1 && !(r in uncertain)) for r in roots]
	sort(result; by = s -> s.staves[1].min_y, alg = MergeSort)
end

# --- Systems repaired ----------------------------------------------------------------------------------------------

homr_flatten(systems::Vector{HomrSystem}) = HomrStave[s for system in systems for s in system.staves]

"""`_layout`: the layout of a system, whether each of its staves is a grand staff."""
homr_layout(system::HomrSystem) = Tuple(s.grandstaff for s in system.staves)

homr_uniform(systems::Vector{HomrSystem}) = length(unique(homr_layout.(systems))) == 1

"""How often each layout comes (`Counter`)."""
function homr_count(layouts)
	counts = Dict{Tuple{Vararg{Bool}}, Int}()
	for l in layouts
		counts[l] = get(counts, l, 0) + 1
	end
	counts
end

"""`_most_common`: the layout that comes most often; nothing if there is none, or two come equally often."""
function homr_most_common(counts::Dict)
	isempty(counts) && return nothing
	top = maximum(values(counts))
	best = [l for (l, n) in counts if n == top]
	length(best) == 1 ? only(best) : nothing
end

"""`_vertical_gap`: the median gap between two staves at the places across both have; nothing if they have none."""
function homr_vertical_gap(upper::HomrStave, lower::HomrStave)
	above = Dict(round(Int, p.x) => p for p in upper.grid)
	gaps = [p.y[1] - above[round(Int, p.x)].y[end] for p in lower.grid if haskey(above, round(Int, p.x))]
	isempty(gaps) ? nothing : median(gaps)
end

"""
`_possible_grandstaffs`: the pairs of neighbouring staves (not grand staffs) that may form a grand staff: they share
places across and, in spaces, lie no further apart than one and a half times the median gap of the grand staffs on the
page. With `strict`, staves of separate systems must also be closer to each other than four fifths of the gaps to the
staves just above and below, else the pairing is a guess; without `guess_lone`, so must two staves that are systems
of their own, as evenly spaced staves do not show which belong together.
"""
function homr_possible_grand_staffs(systems::Vector{HomrSystem}, strict::Bool, guess_lone::Bool = true)
	flat = homr_flatten(systems)
	system_of = IdDict{HomrStave, Int}(s => i for (i, system) in enumerate(systems) for s in system.staves)
	grand_gaps = [(p.y[6] - p.y[5]) * 4 / (p.y[5] - p.y[1]) for s in flat if s.grandstaff for p in s.grid if length(p.y) == 10]
	max_gap = isempty(grand_gaps) ? Inf : 1.5 * median(grand_gaps)
	measured = [homr_vertical_gap(flat[i], flat[i + 1]) for i in 1:length(flat) - 1]
	gaps = [m === nothing ? flat[i + 1].min_y - flat[i].max_y : m for (i, m) in enumerate(measured)]
	result = Set{NTuple{2, HomrStave}}()
	for i in 1:length(flat) - 1
		upper, lower, gap = flat[i], flat[i + 1], measured[i]
		unit = min(upper.unit, lower.unit)
		(upper.grandstaff || lower.grandstaff || gap === nothing || gap > max_gap * unit) && continue
		neighbours = [gaps[j] for j in (i - 1, i + 1) if 1 <= j <= length(gaps) && !flat[j].grandstaff && !flat[j + 1].grandstaff]
		connected = system_of[upper] == system_of[lower]
		lone = all(length(systems[system_of[s]].staves) == 1 for s in (upper, lower))
		guess = !strict && (guess_lone || !lone)
		(guess || connected || all(gap < 0.8n for n in neighbours)) && push!(result, (upper, lower))
	end
	result
end

"""
`_fit_to_layout`: the staves fitted to the layout, two staves that may form a grand staff merged where the layout has
one (its brace missed); nothing if they do not fit.
"""
function homr_fit_layout(staves::Vector{HomrStave}, layout::Tuple, grand::Set{NTuple{2, HomrStave}})
	result = HomrStave[]
	i = 1
	for is_grand in layout
		if i <= length(staves) && staves[i].grandstaff == is_grand
			push!(result, staves[i])
			i += 1
		elseif is_grand && i + 1 <= length(staves) && !staves[i].grandstaff && !staves[i + 1].grandstaff && (staves[i], staves[i + 1]) in grand
			push!(result, homr_merge(staves[i], staves[i + 1]))
			i += 2
		else
			return nothing
		end
	end
	i == length(staves) + 1 ? result : nothing
end

"""
`_fit_neighbors`: the systems from `start` on fitted to the layout, as few as fit: their staves and the next system;
nothing if none fit. With no grand staff in the layout, only a group with a system of several staves among them is
joined, as nothing else tells which staves belong together.
"""
function homr_fit_neighbours(systems::Vector{HomrSystem}, start::Int, layout::Tuple, grand::Set{NTuple{2, HomrStave}})
	for stop in start:length(systems)
		group = homr_flatten(systems[start:stop])
		length(group) > 2 * length(layout) && return nothing
		count = stop - start + 1
		(!any(layout) && length(group) == count > 1) && continue
		fitted = homr_fit_layout(group, layout, grand)
		fitted === nothing || return (fitted, stop + 1)
	end
	nothing
end

"""
`_repair_systems`: the systems that repeat the layout split, unless the network is sure of them, and neighbouring
systems that together have it joined; other systems kept, as the layout can change on a page (a piano introduction
before the voice comes in). Two staves become a grand staff only if they may ([`homr_possible_grand_staffs`](@ref)).
"""
function homr_repair(systems::Vector{HomrSystem}, layout::Tuple; strict::Bool = false, guess_lone::Bool = true)
	grand = homr_possible_grand_staffs(systems, strict, guess_lone)
	result = HomrSystem[]
	i = 1
	while i <= length(systems)
		if homr_layout(systems[i]) == layout
			push!(result, systems[i])
			i += 1
			continue
		end
		row = systems[i].staves
		repeats = length(row) ÷ length(layout)
		if repeats > 1 && homr_layout(systems[i]) == Tuple(repeat(collect(layout), repeats)) && !systems[i].certain
			append!(result, [HomrSystem(row[k:k + length(layout) - 1]) for k in 1:length(layout):length(row)])
			i += 1
			continue
		end
		fit = homr_fit_neighbours(systems, i, layout, grand)
		if fit === nothing
			push!(result, systems[i])
			i += 1
		else
			fitted, i = fit
			push!(result, HomrSystem(fitted))
		end
	end
	result
end

"""
`_repair_score`: the staves in systems of the layout after the repair, strictly; a system that splits one found or
merges two staves into a grand staff counts half, as it goes against what was found, and systems joined count fully,
as what joins them is often missed.
"""
function homr_repair_score(systems::Vector{HomrSystem}, layout::Tuple)
	system_of = IdDict{HomrStave, HomrSystem}(s => system for system in systems for s in system.staves)
	score = 0.0
	for row in homr_repair(systems, layout; strict = true)
		homr_layout(row) == layout || continue
		contradicts = any(row.staves) do s
			source = get(system_of, s, nothing)
			source === nothing || !all(any(t === u for u in row.staves) for t in source.staves)
		end
		score += (length(row.staves) + sum(layout)) * (contradicts ? 0.5 : 1.0)
	end
	score
end

"""`_mixed_layouts`: the layouts of systems, and of two neighbouring systems, that mix staves and grand staffs."""
function homr_mixed_layouts(systems::Vector{HomrSystem})
	layouts = Tuple{Vararg{Bool}}[homr_layout(s) for s in systems if length(unique(homr_layout(s))) > 1]
	for i in 1:length(systems) - 1
		pair = (homr_layout(systems[i])..., homr_layout(systems[i + 1])...)
		pair in ((false, true), (true, false)) && push!(layouts, pair)
	end
	homr_count(layouts)
end

function homr_shown_by_mixed(systems::Vector{HomrSystem}, layout::Tuple)
	mixed = homr_mixed_layouts(systems)
	homr_most_common(mixed) == layout && get(mixed, layout, 0) > 1
end

"""
`_common_layout`: the layout most systems share. Systems and neighbouring systems that mix staves and grand staffs
decide, if a layout of them comes at least twice, as they show how a system is built; otherwise the layout that
repairs the most staves ([`homr_repair_score`](@ref)), then the most common. A layout of several grand staffs must be
found twice, as a crease can join them.
"""
function homr_common_layout(systems::Vector{HomrSystem})
	mixed = homr_mixed_layouts(systems)
	layout = homr_most_common(mixed)
	(layout !== nothing && mixed[layout] > 1) && return layout
	counts = homr_count(homr_layout.(systems))
	candidates = [l for l in sort(collect(union(keys(counts), keys(mixed)))) if !(length(l) > 1 && all(l) && get(counts, l, 0) < 2)]
	isempty(candidates) && return nothing
	best, best_key = nothing, nothing
	for l in candidates
		key = (homr_repair_score(systems, l), get(counts, l, 0))
		(best_key === nothing || key > best_key) && ((best, best_key) = (l, key))
	end
	best
end

"""
`_drop_single_staff_at_end`: on a page of grand staffs, the one stave below the last system left out, as it is most
likely found by mistake.
"""
function homr_drop_last_stave(systems::Vector{HomrSystem}, layout::Tuple)
	single = [s for s in systems if homr_layout(s) == (false,)]
	(!(false in layout) && length(single) == 1 && single[1] === systems[end] && length(systems) >= 3) || return systems
	systems[1:end - 1]
end

"""
`_find_periodic_core`: the shortest layout of staves and grand staffs that repeats at least twice, a period of other
staves allowed at each edge of the page: (period, staves before, staves after), the fewest left out first, then the
shortest period; nothing if no layout repeats.
"""
function homr_periodic_core(flat::Vector{HomrStave})
	layout = [s.grandstaff for s in flat]
	n = length(layout)
	best = nothing
	for period in 1:n ÷ 2, front in 0:period, back in 0:period
		core = layout[front + 1:n - back]
		(length(core) < 2period || length(core) % period != 0) && continue
		all(core[k:k + period - 1] == core[1:period] for k in 1:period:length(core)) || continue
		candidate = (front + back, period, front, back)
		(best === nothing || candidate[1:2] < best[1:2]) && (best = candidate)
	end
	best === nothing ? nothing : best[2:4]
end

"""
`_regroup_by_pattern`: the staves grouped by a repeating layout of staves and grand staffs (a voice and a piano), the
staves at the edges that break it systems of their own, only if nothing was grouped before; nothing if there is no
such layout.
"""
function homr_regroup(systems::Vector{HomrSystem})
	flat = homr_flatten(systems)
	core = homr_periodic_core(flat)
	core === nothing && return nothing
	period, front, back = core
	stop = length(flat) - back
	mixes = length(Set(s.grandstaff for s in flat[front + 1:front + period])) == 2
	trimmed = front > 0 || back > 0
	nothing_grouped = all(length(s.staves) == 1 for s in systems)
	(!mixes || (trimmed && !nothing_grouped)) && return nothing
	vcat([HomrSystem([s]) for s in flat[1:front]], [HomrSystem(flat[i:i + period - 1]) for i in front + 1:period:stop],
		[HomrSystem([s]) for s in flat[stop + 1:end]])
end

"""
`_convert_to_layout`: the system with its grand staffs merged or split to the layout; nothing if a grand staff cannot
be split or two staves cannot be merged.
"""
function homr_convert(system::HomrSystem, layout::Tuple)
	homr_layout(system) == layout && return system
	single = HomrStave[]
	for s in system.staves
		parts = s.grandstaff ? homr_split(s) : (s,)
		parts === nothing && return nothing
		append!(single, parts)
	end
	staves = HomrStave[]
	k = 0
	for is_grand in layout
		k += 1
		k <= length(single) || return nothing
		s = single[k]
		if is_grand
			k += 1
			k <= length(single) || return nothing
			homr_vertical_gap(s, single[k]) === nothing && return nothing
			s = homr_merge(s, single[k])
		end
		push!(staves, s)
	end
	HomrSystem(staves, system.certain)
end

"""
`_unify_grand_staffs`: when every system has as many staves, but a brace was missed or found by mistake in some, the
systems brought to the most common layout.
"""
function homr_unify(systems::Vector{HomrSystem})
	length(Set(sum(s.grandstaff ? 2 : 1 for s in system.staves) for system in systems)) == 1 || return systems
	layout = homr_most_common(homr_count(homr_layout.(systems)))
	layout === nothing && return systems
	converted = [homr_convert(s, layout) for s in systems]
	any(isnothing, converted) ? systems : HomrSystem[c for c in converted]
end

"""
	homr_repair_systems(systems::Vector{HomrSystem}) -> Vector{HomrSystem}

The systems of a page repaired towards the layout most of them share, as homr's `repair_systems` repairs them
(`_ensure_same_number_of_staffs`): grand staffs brought to the most common layout where every system has as many
staves; systems that repeat the layout split and neighbouring systems joined; when that leaves systems of several
layouts and the network was sure of none, the staves grouped by a layout that repeats; and on a page of grand staffs,
one stave below the last system left out. Systems of another layout are kept, as the layout can change on a page.
"""
function homr_repair_systems(systems::Vector{HomrSystem})
	systems = homr_unify(systems)
	(homr_uniform(systems) && length(systems[1].staves) > 1) && return systems
	layout = homr_common_layout(systems)
	repaired = layout === nothing ? systems : homr_repair(systems, layout; guess_lone = homr_shown_by_mixed(systems, layout))
	if !homr_uniform(repaired) && !any(s.certain for s in systems)
		regrouped = homr_regroup(systems)
		regrouped === nothing || return regrouped
	end
	layout === nothing ? repaired : homr_drop_last_stave(repaired, layout)
end

"""
	homr_systems(symbols::HomrSymbols, staves::Vector{HomrStave}, relations::HomrRelations) -> Vector{HomrSystem}

The systems of a page from its staves ([`homr_staves`](@ref), their symbols placed by [`homr_place_symbols!`](@ref)),
as homr groups them (`group_staffs`, then `repair_systems`): staves side by side that the network of pieces sees as one
stave joined; staves one above the other grouped into systems and grand staffs by what the network of staff relations
sees in their left margin; and the systems repaired towards the layout most of them share
([`homr_repair_systems`](@ref)). `relations` is [`load_homr_relations`](@ref)'s.
"""
function homr_systems(s::HomrSymbols, staves::Vector{HomrStave}, relations::HomrRelations)
	staves = homr_join_pieces(s, staves, relations.horizontal)
	pairs, crops = homr_vertical_inputs(s, staves)
	homr_repair_systems(homr_group(staves, pairs, homr_probabilities(relations.vertical, crops)))
end
