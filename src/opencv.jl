# Follows OpenCV 5.1 (modules/imgproc/src/contours_new.cpp, box_filter.simd.hpp and clahe.cpp), Apache License 2.0.
#
# The routines of OpenCV that homr prepares a page with, beyond those Seshat gives (`Seshat.opencv_grey`,
# `Seshat.fill_poly!`, `Seshat.opencv_morphology`): what each does, computed in Julia's own arithmetic. An image of one
# band is a matrix of rows by columns, as OpenCV holds it; a page is Seshat's (bands, width, height), in red, green and
# blue.

"""The place, from 1, that OpenCV's `BORDER_REFLECT_101` takes for place `i` (from 1) of `n`: mirrored about the ends."""
function reflect101(i::Int, n::Int)
	n == 1 && return 1
	while !(1 <= i <= n)
		i = i < 1 ? 2 - i : 2n - i
	end
	i
end

# --- Contours --------------------------------------------------------------------------------------------------------

"""The moves to the eight neighbours of a pixel, from the right turning anticlockwise on the page, as (dx, dy)."""
const CHAIN_MOVES = ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))

"""A border found by [`opencv_contours`](@ref), a node of OpenCV's tree of borders (`contours_common.hpp`)."""
mutable struct ContourNode
	parent::Int
	first_child::Int
	prev::Int
	next::Int
	ctable_next::Int
	hole::Bool
	origin::NTuple{2, Int}          # its first pixel, in the framed image (x, y from 0)
	rect::NTuple{4, Int}            # its bounding box in the framed image: x, y, width, height
	points::Vector{NTuple{2, Int}}
end

ContourNode(hole::Bool, origin::NTuple{2, Int}) = ContourNode(-1, -1, -1, -1, -1, hole, origin, (0, 0, 0, 0), NTuple{2, Int}[])

"""
The state of OpenCV's `ContourScanner_` (`contours_new.cpp`) over `image`, the mask framed by a pixel of background
on each side, rows by columns, 0 for background and 1 for a region, borders marked as they are followed.
"""
mutable struct ContourScanner
	image::Matrix{Int8}
	mode::Symbol
	simple::Bool
	pt::NTuple{2, Int}
	lnbd::NTuple{2, Int}
	nbd::Int8
	nodes::Vector{ContourNode}      # node k (from 0, the root) at k + 1
	ctable::Vector{Int}             # the last border marked with each value, by value + 1
end

"""The place in the framed image of the pixel (x, y), from 0."""
@inline pixel_index(scanner::ContourScanner, x::Int, y::Int) = x * size(scanner.image, 1) + y + 1

@inline chain_step(rows::Int, s::Integer) = CHAIN_MOVES[(s & 7) + 1][1] * rows + CHAIN_MOVES[(s & 7) + 1][2]

"""
	opencv_contours(mask; mode = :tree, simple = true) -> Vector{Vector{NTuple{2, Int}}}

The borders of the regions of `mask` (rows by columns, set where not 0), its pixels touching across sides or corners,
and of the holes in them, as OpenCV's `findContours` gives them: each the pixels (x, y) from 0 along it, from its
first pixel row by row, only the ends of its straight runs with `simple` (`CHAIN_APPROX_SIMPLE`), all its pixels
without (`CHAIN_APPROX_NONE`). With `mode = :tree` (`RETR_TREE`) every border, each followed by those inside it,
the latest found first at each level; with `:external` (`RETR_EXTERNAL`) only the outer borders of the regions not inside a hole of another, the latest found
first. Beyond the image is background.
"""
function opencv_contours(mask::AbstractMatrix; mode::Symbol = :tree, simple::Bool = true)
	mode in (:external, :tree) || throw(ArgumentError("mode must be :external or :tree"))
	height, width = size(mask)
	image = zeros(Int8, height + 2, width + 2)
	@inbounds for x in 1:width, y in 1:height
		image[y + 1, x + 1] = mask[y, x] != 0 ? Int8(1) : Int8(0)
	end
	root = ContourNode(true, (0, 0))
	root.rect = (0, 0, width + 2, height + 2)
	scanner = ContourScanner(image, mode, simple, (1, 1), (0, 1), Int8(2), [root], fill(-1, 128))
	while find_next_contour!(scanner)
	end
	# the tree, depth first, each node before those under it, the latest children first (`contourTreeToResults`)
	result = Vector{NTuple{2, Int}}[]
	stack = [0]
	while !isempty(stack)
		k = pop!(stack)
		node = scanner.nodes[k + 1]
		k != 0 && push!(result, node.points)
		child = node.first_child
		child == -1 && continue
		while scanner.nodes[child + 1].next != -1
			child = scanner.nodes[child + 1].next
		end
		while child != -1
			push!(stack, child)
			child = scanner.nodes[child + 1].prev
		end
	end
	result
end

"""`ContourScanner_::findNext`: scans on from where the last border was found; whether it found another."""
function find_next_contour!(scanner::ContourScanner)
	image = scanner.image
	height, width = size(image, 1) - 1, size(image, 2) - 1
	x, y = scanner.pt
	last_pos = scanner.lnbd
	prev = image[y + 1, x]
	@inbounds while y < height
		p = Int8(0)
		while x < width
			while x < width
				p = image[y + 1, x + 1]
				p == prev || break
				x += 1
			end
			x >= width && break
			found, last_pos = contour_scan!(scanner, prev, p, last_pos, x, y)
			if found
				scanner.lnbd = last_pos
				return true
			end
			prev = p
			(prev & Int8(-2)) != 0 && (last_pos = (x, last_pos[2]))
			x += 1
		end
		last_pos = (0, y + 1)
		x = 1
		prev = Int8(0)
		y += 1
	end
	false
end

"""`ContourScanner_::contourScan`: whether a border begins at (x, y), and if so follows it; and the last border met."""
function contour_scan!(scanner::ContourScanner, prev::Int8, p::Int8, last_pos::NTuple{2, Int}, x::Int, y::Int)
	image = scanner.image
	hole = false
	if !(prev == 0 && p == 1)
		(p != 0 || prev < 1) && return false, last_pos
		(prev & Int8(-2)) != 0 && (last_pos = (x - 1, last_pos[2]))
		hole = true
	end
	scanner.mode == :external && (hole || image[last_pos[2] + 1, last_pos[1] + 1] > 0) && return false, last_pos
	parent = -1
	if scanner.mode != :tree || last_pos[1] <= 0
		parent = 0
	else
		lval = Int(image[last_pos[2] + 1, last_pos[1] + 1] & Int8(0x7f))
		parent = first_bounding_contour(scanner, last_pos, y, lval)
		node = scanner.nodes[parent + 1]
		node.hole == hole && (parent = node.parent != -1 ? node.parent : 0)
	end
	last_pos = (x - (hole ? 1 : 0), last_pos[2])
	k = make_contour!(scanner, hole, x, y)
	add_child!(scanner.nodes, parent, k)
	scanner.pt = (x + 1, y)
	true, last_pos
end

"""`Tree::addChild`: node `k` the first child of node `parent`."""
function add_child!(nodes::Vector{ContourNode}, parent::Int, k::Int)
	p, c = nodes[parent + 1], nodes[k + 1]
	if p.first_child != -1
		nodes[p.first_child + 1].prev = k
		c.next = p.first_child
	end
	p.first_child = k
	c.parent = parent
	c.prev = -1
end

"""`ContourScanner_::makeContour`: follows the border that begins at (x, y), a hole's at the pixel before it."""
function make_contour!(scanner::ContourScanner, hole::Bool, x::Int, y::Int)
	start = (x - (hole ? 1 : 0), y)
	node = ContourNode(hole, start)
	push!(scanner.nodes, node)
	k = length(scanner.nodes) - 1
	if scanner.mode == :tree
		lval = scanner.nbd
		nbd = (scanner.nbd + Int8(1)) & Int8(0x7f)
		scanner.nbd = nbd == 0 ? Int8(3) : nbd
		fetch_contour!(scanner, node, lval)
		node.ctable_next = scanner.ctable[lval + 1]
		scanner.ctable[lval + 1] = k
	else
		fetch_contour!(scanner, node, Int8(2))
	end
	k
end

"""
`icvFetchContourEx`: follows the border of `node` from its first pixel, marking its pixels with `nbd` (with the
sign bit where the region lies to their left), keeping its points and its bounding box.
"""
function fetch_contour!(scanner::ContourScanner, node::ContourNode, nbd::Int8)
	image = scanner.image
	rows = size(image, 1)
	i0 = pixel_index(scanner, node.origin...)
	marked = nbd | Int8(-128)
	x, y = node.origin[1] - 1, node.origin[2] - 1          # in the image without its frame
	minx, miny, maxx, maxy = x, y, x, y
	s_end = s = node.hole ? 0 : 4
	i1 = i0
	while true
		s = (s - 1) & 7
		i1 = i0 + chain_step(rows, s)
		(image[i1] == 0 && s != s_end) || break
	end
	if s == s_end
		image[i0] = marked
		push!(node.points, (x, y))
	else
		i3, i4 = i0, i0
		prev_s = s ⊻ 4
		while true
			s_end = s
			s = min(s, 15)
			while s < 15
				s += 1
				i4 = i3 + chain_step(rows, s)
				image[i4] != 0 && break
			end
			s &= 7
			if 1 <= s && s - 1 < s_end
				image[i3] = marked
			elseif image[i3] == 1
				image[i3] = nbd
			end
			(s != prev_s || !scanner.simple) && push!(node.points, (x, y))
			if s != prev_s
				if x < minx
					minx = x
				elseif x > maxx
					maxx = x
				end
				if y < miny
					miny = y
				elseif y > maxy
					maxy = y
				end
			end
			prev_s = s
			x, y = x + CHAIN_MOVES[s + 1][1], y + CHAIN_MOVES[s + 1][2]
			(i4 == i0 && i3 == i1) && break
			i3 = i4
			s = (s + 4) & 7
		end
	end
	node.rect = (minx + 1, miny + 1, maxx - minx + 1, maxy - miny + 1)
	node
end

"""
`ContourScanner_::findFirstBoundingContour`: of the borders marked `lval`, the one around the place `last_pos` of row
`y`, the latest first, a border taken when the one before it does not pass through that place (`icvTraceContour`).
"""
function first_bounding_contour(scanner::ContourScanner, last_pos::NTuple{2, Int}, y::Int, lval::Int)
	result = -1
	k = scanner.ctable[lval + 1]
	while k != -1
		node = scanner.nodes[k + 1]
		rx, ry, rw, rh = node.rect
		if last_pos[1] - rx < rw && last_pos[2] - ry < rh
			if result != -1
				r = scanner.nodes[result + 1]
				trace_contour(scanner, r.origin, (last_pos[1], y), r.hole) && break
			end
			result = k
		end
		k = node.ctable_next
	end
	result
end

"""`icvTraceContour`: whether the border from `start` reaches `stop` as the last border a scan of the rows meets there."""
function trace_contour(scanner::ContourScanner, start::NTuple{2, Int}, stop::NTuple{2, Int}, hole::Bool)
	image = scanner.image
	rows = size(image, 1)
	stop_index = pixel_index(scanner, stop...)
	i0 = pixel_index(scanner, start...)
	s_end = hole ? 0 : 4
	s = s_end
	i1 = i0
	while true
		s = (s - 1) & 7
		i1 = i0 + chain_step(rows, s)
		(image[i1] == 0 && s != s_end) || break
	end
	i3, i4 = i0, i0
	s == s_end && return i3 == stop_index
	while true
		s = min(s, 15)
		while s < 15
			s += 1
			i4 = i3 + chain_step(rows, s)
			image[i4] != 0 && break
		end
		if i3 == stop_index
			(image[i3] & Int8(-128)) == 0 && return true
			t = s
			while true
				t = (t - 1) & 7
				image[i3 + chain_step(rows, t)] != 0 && break
				t == 0 && return true
			end
		end
		(i4 == i0 && i3 == i1) && break
		i3 = i4
		s = (s + 4) & 7
	end
	false
end

"""OpenCV's `boundingRect` of the pixels `points` (x, y): its left, top, width and height."""
function bounding_rect(points::AbstractVector{NTuple{2, Int}})
	x0, x1 = extrema(first.(points))
	y0, y1 = extrema(last.(points))
	(x0, y0, x1 - x0 + 1, y1 - y0 + 1)
end

# --- Filters ---------------------------------------------------------------------------------------------------------

"""
OpenCV's `blur` of each band of `image` (bands, width, height) by a box of `k` by `k` pixels, `BORDER_REFLECT_101`: the
sum of the box divided by its area, rounded to the nearest.
"""
function opencv_blur(image::AbstractArray{UInt8, 3}, k::Int)
	bands, width, height = size(image)
	d = k * k
	a = k ÷ 2
	across = zeros(Int, bands, width, height)
	@inbounds for y in 1:height, x in 1:width, dx in -a:k - 1 - a
		xx = reflect101(x + dx, width)
		for b in 1:bands
			across[b, x, y] += image[b, xx, y]
		end
	end
	out = similar(image)
	@inbounds for y in 1:height, x in 1:width, b in 1:bands
		s = 0
		for dy in -a:k - 1 - a
			s += across[b, x, reflect101(y + dy, height)]
		end
		out[b, x, y] = UInt8(round(Int, s / d))
	end
	out
end

"""
	opencv_clahe(grey; clip = 1.0, tiles = (8, 8)) -> Matrix{UInt8}

OpenCV's contrast-limited adaptive histogram equalisation (`createCLAHE(clipLimit, tileGridSize).apply`) of `grey`
(width, height): the image cut into `tiles` (across, down), extended by `BORDER_REFLECT_101` at the right and the bottom
when it does not divide evenly (by a whole tile where it does, as OpenCV extends it); in each tile the histogram cut at
`clip` times its area over 256, what is cut spread over its 256 levels, and its sums scaled to 255; each pixel mapped
by the four tiles around it, weighed by its distance from their middles, rounded.
"""
function opencv_clahe(grey::AbstractMatrix{UInt8}; clip::Real = 1.0, tiles::NTuple{2, Int} = (8, 8))
	width, height = size(grey)
	nx, ny = tiles
	ew, eh = (width % nx == 0 && height % ny == 0) ? (width, height) : (width + nx - width % nx, height + ny - height % ny)
	tw, th = ew ÷ nx, eh ÷ ny
	area = tw * th
	limit = clip > 0 ? max(trunc(Int, clip * area / 256), 1) : 0
	lut_scale = 255 / area
	luts = Array{UInt8}(undef, 256, nx, ny)
	histogram = zeros(Int, 256)
	for ty in 1:ny, tx in 1:nx
		fill!(histogram, 0)
		@inbounds for y in (ty - 1) * th + 1:ty * th, x in (tx - 1) * tw + 1:tx * tw
			histogram[grey[reflect101(x, width), reflect101(y, height)] + 1] += 1
		end
		if limit > 0
			clipped = 0
			for i in 1:256
				if histogram[i] > limit
					clipped += histogram[i] - limit
					histogram[i] = limit
				end
			end
			batch = clipped ÷ 256
			residual = clipped - batch * 256
			histogram .+= batch
			if residual != 0
				residual_step = max(256 ÷ residual, 1)
				i = 0
				while i < 256 && residual > 0
					histogram[i + 1] += 1
					i += residual_step
					residual -= 1
				end
			end
		end
		total = 0
		for i in 1:256
			total += histogram[i]
			luts[i, tx, ty] = UInt8(clamp(round(Int, total * lut_scale), 0, 255))
		end
	end
	columns = map(0:width - 1) do x
		txf = x / tw - 0.5
		tx1 = floor(Int, txf)
		xa = txf - tx1
		(max(tx1, 0) + 1, min(tx1 + 1, nx - 1) + 1, xa, 1 - xa)
	end
	out = similar(grey, UInt8)
	@inbounds for y in 0:height - 1
		tyf = y / th - 0.5
		ty1 = floor(Int, tyf)
		ya = tyf - ty1
		ya1 = 1 - ya
		t1, t2 = max(ty1, 0) + 1, min(ty1 + 1, ny - 1) + 1
		for x in 0:width - 1
			c1, c2, xa, xa1 = columns[x + 1]
			v = grey[x + 1, y + 1] + 1
			above = luts[v, c1, t1] * xa1 + luts[v, c2, t1] * xa
			below = luts[v, c1, t2] * xa1 + luts[v, c2, t2] * xa
			res = above * ya1 + below * ya
			out[x + 1, y + 1] = UInt8(clamp(round(Int, res), 0, 255))
		end
	end
	out
end
