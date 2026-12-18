# Ported from homr (https://github.com/liebharc/homr, commit 59b18cc), Copyright Christian Liebhardt and contributors,
# GNU Affero General Public License 3.0: homr/noise_filtering.py, bounding_boxes.py, bar_line_detection.py,
# note_detection.py (combine_noteheads_with_stems), staff_detection.py (make_lines_stronger, break_wide_fragments) and
# main.py (load_and_preprocess_predictions, predict_symbols, the first part of detect_single_staffs).
#
# From the classes of a page's pixels to the shapes homr finds the staves and notes by: rotated rectangles around the
# pieces of stave line, stems and rests, clefs and keys and bar lines, and ellipses around the noteheads, each with the
# border it was found from.

"""
A shape homr finds (`RotatedBoundingBox` or `BoundingEllipse`): its centre, its width and height and its angle in
degrees, turned to lie within 45 degrees of level (`AngledBoundingBox`), the border of pixels it was found around
(`contour`) and the polygon it is tested for overlaps by (`polygon`): the corners of the rectangle, or the ellipse
drawn every degree.
"""
struct HomrBox
	ellipse::Bool
	centre::NTuple{2, Float64}
	size::NTuple{2, Float64}
	angle::Float64
	contour::Vector{NTuple{2, Int}}
	polygon::Vector{NTuple{2, Int}}
end

Base.show(io::IO, b::HomrBox) = print(io, b.ellipse ? "ellipse" : "box", " at (", round(b.centre[1]; digits = 1), ", ",
	round(b.centre[2]; digits = 1), "), ", round(b.size[1]; digits = 1), "×", round(b.size[2]; digits = 1), ", ",
	round(b.angle; digits = 1), "°")

"""A rectangle or ellipse as OpenCV gives it: its centre, its width and height, and its angle in degrees."""
const HomrRect = ShapeRect

"""`AngledBoundingBox.__init__`: the angle brought within 45 degrees of level, the sides swapped when it turns by 90."""
function homr_level(rect::HomrRect)
	(c, (w, h), angle) = rect
	angle > 135 && return (c, (w, h), angle - 180)
	angle < -135 && return (c, (w, h), angle + 180)
	angle > 45 && return (c, (h, w), angle - 90)
	angle < -45 && return (c, (h, w), angle + 90)
	(c, (w, h), angle)
end

"""`RotatedBoundingBox(rect, contour)`: its polygon the corners of `rect`, cut to whole pixels towards 0."""
function homr_rectangle(rect::HomrRect, contour::Vector{NTuple{2, Int}})
	polygon = [(trunc(Int, x), trunc(Int, y)) for (x, y) in Seshat.box_points(rect)]
	(c, s, a) = homr_level(rect)
	HomrBox(false, c, s, a, contour, polygon)
end

"""`BoundingEllipse(rect, contour)`: its polygon the ellipse of `rect` every degree, its numbers cut to whole numbers."""
function homr_ellipse(rect::HomrRect, contour::Vector{NTuple{2, Int}})
	(cx, cy), (w, h), angle = rect
	polygon = ellipse_polygon((trunc(Int, cx), trunc(Int, cy)), (trunc(Int, w / 2), trunc(Int, h / 2)), trunc(Int, angle))
	(c, s, a) = homr_level(rect)
	HomrBox(true, c, s, a, contour, polygon)
end

"""The box `b` with its sides grown by `t` (`make_box_thicker`), of its kind; the box itself for no growth."""
function homr_thicker(b::HomrBox, t::Real)
	rect = (b.centre, (b.size[1] + t, b.size[2] + t), b.angle)
	b.ellipse ? homr_ellipse(rect, b.contour) : (t <= 0 ? b : homr_rectangle(rect, b.contour))
end

"""`_can_shapes_possibly_touch`: whether the centres of `a` and `b` are no further apart than their longer sides."""
homr_may_touch(a::HomrBox, b::HomrBox) =
	hypot(a.centre[1] - b.centre[1], a.centre[2] - b.centre[2]) <= maximum(a.size) + maximum(b.size)

"""
`do_polygons_overlap`: whether two polygons share some area (OpenCV's `intersectConvexConvex`), or else touch, a corner
of one within or on the other (`pointPolygonTest`).
"""
homr_polygons_overlap(p1::Vector{NTuple{2, Int}}, p2::Vector{NTuple{2, Int}}) = convex_polygons_meet(p1, p2)

"""`is_overlapping`: whether the shapes `a` and `b` overlap."""
homr_overlapping(a::HomrBox, b::HomrBox) = homr_may_touch(a, b) && homr_polygons_overlap(a.polygon, b.polygon)

"""`TouchFilter.candidates`: the places (from 1) of the `boxes` from `start` that might touch `b`, in order."""
function homr_candidates(boxes::Vector{HomrBox}, b::HomrBox, start::Int = 1)
	major = maximum(b.size)
	[j for j in start:length(boxes) if hypot(boxes[j].centre[1] - b.centre[1], boxes[j].centre[2] - b.centre[2]) <=
		maximum(boxes[j].size) + major + 1]
end

"""
`merge_overlaying_bounding_boxes`: the boxes in groups of those that overlap, directly or through others, each group
in the order of its first box, its boxes in order.
"""
function homr_overlap_groups(boxes::Vector{HomrBox})
	n = length(boxes)
	parent = collect(1:n)
	root(i) = parent[i] == i ? i : (parent[i] = root(parent[i]))
	for i in 1:n - 1, j in homr_candidates(boxes, boxes[i], i + 1)
		if root(i) != root(j) && homr_overlapping(boxes[i], boxes[j])
			parent[root(j)] = root(i)
		end
	end
	groups = Dict{Int, Vector{HomrBox}}()
	order = Int[]
	for i in 1:n
		r = root(i)
		haskey(groups, r) || push!(order, r)
		push!(get!(groups, r, HomrBox[]), boxes[i])
	end
	[groups[r] for r in order]
end

"""`_has_box_valid_size`: both sides of the rectangle more than 0."""
homr_valid(rect::HomrRect) = !isnan(rect[2][1]) && !isnan(rect[2][2]) && rect[2][1] > 0 && rect[2][2] > 0

"""
`create_rotated_bounding_boxes`: a rectangle of least area around each border of `mask` (rows by columns, all its
borders, OpenCV's `RETR_TREE`), those of no area left out, and those whose sides (as levelled) are below `min_size` or
above `max_size` (where it is more than 0); unless `merge` is false, those that overlap merged, each group the
rectangle around all their borders.
"""
function homr_rectangles(mask::AbstractMatrix; merge::Bool = true, min_size = nothing, max_size = nothing)
	boxes = HomrBox[]
	for contour in opencv_contours(mask; mode = :tree)
		rect = Seshat.min_area_rect(contour)
		homr_valid(rect) || continue
		b = homr_rectangle(rect, contour)
		min_size !== nothing && (b.size[1] < min_size[1] || b.size[2] < min_size[2]) && continue
		if max_size !== nothing
			(max_size[1] > 0 && b.size[1] > max_size[1]) && continue
			(max_size[2] > 0 && b.size[2] > max_size[2]) && continue
		end
		push!(boxes, b)
	end
	merge || return boxes
	[homr_rectangle(Seshat.min_area_rect(reduce(vcat, [b.contour for b in g])), reduce(vcat, [b.contour for b in g]))
		for g in homr_overlap_groups(boxes)]
end

"""
`create_bounding_ellipses`: the ellipse fitted to each border of `mask` of five points or more (OpenCV's
`fitEllipse`, its perturbations drawn from `rng`), those of no area or with a side below `min_size` left out; those
that overlap merged, each group the ellipse in the rectangle of least area around all their borders.
"""
function homr_ellipses(mask::AbstractMatrix, rng::Random.AbstractRNG; min_size = nothing)
	boxes = HomrBox[]
	for contour in opencv_contours(mask; mode = :tree)
		length(contour) < 5 && continue
		rect = fit_ellipse(contour, rng)
		homr_valid(rect) || continue
		b = homr_ellipse(rect, contour)
		min_size !== nothing && (b.size[1] < min_size[1] || b.size[2] < min_size[2]) && continue
		push!(boxes, b)
	end
	[homr_ellipse(Seshat.min_area_rect(reduce(vcat, [b.contour for b in g])), reduce(vcat, [b.contour for b in g]))
		for g in homr_overlap_groups(boxes)]
end

"""
`break_wide_fragments`: each piece of stave line wider than `limit` cut into pieces of up to `limit` from its left,
each piece's border sharing a point with the next, so that the pieces follow a curved line.
"""
function homr_break_wide(fragments::Vector{HomrBox}; limit::Int = 100)
	result = HomrBox[]
	for fragment in fragments
		remaining = fragment
		while remaining.size[1] > limit
			min_x = minimum(first.(remaining.contour))
			left = sort([p for p in remaining.contour if p[1] < min_x + limit]; by = first, alg = MergeSort)
			right = sort([p for p in remaining.contour if p[1] >= min_x + limit]; by = first, alg = MergeSort)
			(isempty(left) || isempty(right)) && break
			# the first point of the right part closes the left one, and closes the right one again, as homr appends it
			push!(left, right[1])
			push!(right, left[end])
			push!(result, homr_rectangle(Seshat.min_area_rect(left), left))
			remaining = homr_rectangle(Seshat.min_area_rect(right), right)
		end
		push!(result, remaining)
	end
	result
end

# --- Noise ---------------------------------------------------------------------------------------------------------

"""
`estimate_noise`: the mean absolute response of `tile` (rows by columns, 0 or 255) to the 3 by 3 kernel of 1, -2, 1 /
-2, 4, -2 / 1, -2, 1 (OpenCV's `filter2D`, borders mirrored within the tile).
"""
function homr_noise(tile::AbstractMatrix{UInt8})
	h, w = size(tile)
	kernel = (1, -2, 1, -2, 4, -2, 1, -2, 1)
	total = 0
	for x in 1:w, y in 1:h
		s = 0
		for dy in -1:1, dx in -1:1
			s += kernel[(dy + 1) * 3 + dx + 2] * Int(tile[reflect101(y + dy, h), reflect101(x + dx, w)])
		end
		total += abs(s)
	end
	total / (h * w)
end

"""
`create_noise_grid`: the page cut into tiles of a twentieth of its height and width; a tile whose stave mask is noisy
(more than 50, homr's `image_noise_limit`) next to another such tile is masked out, unless more than half the tiles
would be. The mask (rows by columns, 255 kept), or nothing when none is masked out.
"""
function homr_noise_mask(staff::AbstractMatrix{UInt8})
	grey = staff .* 0xff
	height, width = size(grey)
	m, n = height ÷ 20, width ÷ 20
	rows, cols = cld(height, m), cld(width, n)
	grid = [homr_noise(view(grey, i * m + 1:min((i + 1) * m, height), j * n + 1:min((j + 1) * n, width)))
		for i in 0:rows - 1, j in 0:cols - 1]
	mask = zeros(UInt8, height, width)
	filtered = 0
	for i in 0:rows - 1, j in 0:cols - 1
		neighbours = [grid[ii + 1, jj + 1] for (ii, jj) in ((i - 1, j), (i, j - 1), (i + 1, j), (i, j + 1)) if 0 <= ii < rows && 0 <= jj < cols]
		if grid[i + 1, j + 1] > 50 && any(>(50), neighbours)
			filtered += 1
		else
			mask[i * m + 1:min((i + 1) * m, height), j * n + 1:min((j + 1) * n, width)] .= 0xff
		end
	end
	filtered / (rows * cols) > 0.5 && return nothing
	filtered > 0 ? mask : nothing
end

# --- The symbols of a page -----------------------------------------------------------------------------------------

"""A notehead and the stem that meets it, if any, the stem `:up` or `:down` from it (`NoteheadWithStem`)."""
struct HomrNotehead
	notehead::HomrBox
	stem::Union{HomrBox, Nothing}
	direction::Union{Symbol, Nothing}
end

"""
`combine_noteheads_with_stems`: each notehead, from the top of the page, with the first stem that overlaps it grown
by 15 pixels, up or down as the stem's centre lies above or below the notehead's.
"""
function homr_noteheads_with_stems(noteheads::Vector{HomrBox}, stems::Vector{HomrBox})
	result = HomrNotehead[]
	for notehead in sort(noteheads; by = b -> b.centre[2], alg = MergeSort)
		thicker = homr_thicker(notehead, 15)
		found = false
		for i in homr_candidates(stems, thicker)
			if homr_overlapping(stems[i], thicker)
				push!(result, HomrNotehead(notehead, stems[i], stems[i].centre[2] < notehead.centre[2] ? :up : :down))
				found = true
				break
			end
		end
		found || push!(result, HomrNotehead(notehead, nothing, nothing))
	end
	result
end

"""
The masks of a page (rows by columns, 1 where a pixel is of the class) and its shapes, as homr has them before it looks
for the staves (`detect_single_staffs` up to `detect_staff`): see [`homr_symbols`](@ref).
"""
struct HomrSymbols
	grey::Matrix{UInt8}
	staff::Matrix{UInt8}
	symbols::Matrix{UInt8}
	stems_rests::Matrix{UInt8}
	noteheads_mask::Matrix{UInt8}
	clefs_keys_mask::Matrix{UInt8}
	noteheads::Vector{HomrNotehead}
	staff_fragments::Vector{HomrBox}
	clefs_keys::Vector{HomrBox}
	stems_rests_boxes::Vector{HomrBox}
	bar_lines::Vector{HomrBox}
	notehead_height::Float64
	noise_filtered::Bool
end

Base.show(io::IO, s::HomrSymbols) = print(io, "HomrSymbols(", length(s.noteheads), " noteheads, ",
	length(s.staff_fragments), " pieces of stave line, ", length(s.clefs_keys), " clefs and keys, ",
	length(s.stems_rests_boxes), " stems and rests, ", length(s.bar_lines), " bar lines)")

"""
	homr_symbols(page, classes) -> HomrSymbols

The shapes homr finds on a prepared `page` ([`homr_page`](@ref)) from the classes of its pixels (`classes`, width by
height, as [`segment_page`](@ref) gives them), as `load_and_preprocess_predictions`, `predict_symbols` and
`detect_single_staffs` find them before the staves:

- the masks of each class, tiles of noisy stave mask masked out of all of them and of the page;
- the stave mask thickened by a pixel downwards (an ellipse of 1 by 2);
- the noteheads, the ellipses fitted to the borders of their mask (of at least 4 by 4), merged where they overlap;
- the pieces of stave line, a rectangle around each border of the stave mask (at least 5 by 1, at most 10000 by 100),
  those wider than 100 pixels cut into pieces;
- the clefs and keys (at least 20 by 40, at most 1000 by 1000) and the stems and rests, rectangles merged where they
  overlap;
- each notehead with the stem that meets it, and the median height of the noteheads (with none, the distance between
  the stave lines across the clefs and keys);
- the bar lines: the rectangles around the borders of the stem mask widened by 1 pixel each way and lengthened by 2
  (at least 1 by 5), that meet no notehead and no stem, at least 3 notehead heights tall and at most 2 wide.
"""
function homr_symbols(page::HomrPage, classes::AbstractMatrix{UInt8})
	c = permutedims(classes)                          # rows by columns, as homr holds its masks
	mask(k) = map(v -> v == k ? 0x01 : 0x00, c)
	stems_rests, noteheads_mask, clefs_keys_mask, staff, symbols = mask(1), mask(2), mask(3), mask(4), mask(5)
	grey = permutedims(page.grey)
	noise = homr_noise_mask(staff)
	if noise !== nothing
		for m in (grey, stems_rests, noteheads_mask, clefs_keys_mask, staff, symbols)
			m[noise .== 0] .= 0x00
		end
	end
	# make_lines_stronger: dilated by an ellipse of 1 by 2, then 1 wherever not 0
	staff = map(v -> v > 0 ? 0x01 : 0x00, Seshat.opencv_morphology(staff, Seshat.opencv_ellipse(1, 2), true))
	rng = Random.Xoshiro(0)
	noteheads = homr_ellipses(noteheads_mask, rng; min_size = (4, 4))
	fragments = homr_break_wide(homr_rectangles(staff; merge = false, min_size = (5, 1), max_size = (10000, 100)))
	clefs_keys = homr_rectangles(clefs_keys_mask; min_size = (20, 40), max_size = (1000, 1000))
	stems = homr_rectangles(stems_rests)
	bar_line_mask = Seshat.opencv_morphology(stems_rests, trues(5, 3), true)
	candidates = homr_rectangles(bar_line_mask; merge = false, min_size = (1, 5))
	with_stems = homr_noteheads_with_stems(noteheads, stems)
	# the median height of the noteheads, or, with none, the distance between the lines across the clefs
	height = isempty(with_stems) ? homr_unit_from_clefs(fragments, clefs_keys) : median([n.notehead.size[2] for n in with_stems])
	height === nothing && throw(ArgumentError("homr finds no noteheads and no clefs on the page"))
	all_noteheads = [n.notehead for n in with_stems]
	all_stems = [n.stem for n in with_stems if n.stem !== nothing]
	bar_lines = HomrBox[]
	for line in candidates
		any(homr_overlapping(line, n) for n in all_noteheads) && continue
		any(homr_overlapping(line, s) for s in all_stems) && continue
		line.size[2] < 3height && continue
		line.size[1] > 2height && continue
		push!(bar_lines, line)
	end
	HomrSymbols(grey, staff, symbols, stems_rests, noteheads_mask, clefs_keys_mask, with_stems, fragments, clefs_keys,
		stems, bar_lines, height, noise !== nothing)
end
