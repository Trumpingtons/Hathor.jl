# Follows OpenCV 5.1 (modules/geometry/src/shapedescr.cpp, intersection.cpp and geometry.cpp, and
# modules/imgproc/src/drawing.cpp), Apache License 2.0.
#
# The shapes homr finds around the pieces of a page, beyond those Seshat gives (`Seshat.convex_hull`,
# `Seshat.min_area_rect`, `Seshat.box_points`): the ellipse that fits a border best, the polygon of an ellipse, and
# whether two convex polygons meet, as OpenCV's `fitEllipse`, `ellipse2Poly`, `intersectConvexConvex`,
# `pointPolygonTest` and `rotatedRectangleIntersection` define them, computed in Julia's own arithmetic. And the
# piecewise affine maps homr straightens a stave by: a Delaunay triangulation of its points (Bowyer's and Watson's
# algorithm, in place of OpenCV's `Subdiv2D`), an affine map on each triangle, and an image warped by them.

"""A rectangle or an ellipse as OpenCV gives it: its centre, its width and height, and its angle in degrees."""
const ShapeRect = Tuple{NTuple{2, Float64}, NTuple{2, Float64}, Float64}

# --- Ellipses --------------------------------------------------------------------------------------------------------

"""The mean of `points`, the sum of their distances from it along x and y, and the scale that makes that sum 100."""
function ellipse_frame(points::AbstractVector{<:NTuple{2, Real}})
	cx, cy = mean(first, points), mean(last, points)
	s = sum(abs(p[1] - cx) + abs(p[2] - cy) for p in points)
	(cx, cy), s, 100 / max(s, eps(Float32))
end

"""`points` each moved at random by up to `e` along x and along y, drawn from `rng`."""
shaken(points, e::Real, rng::Random.AbstractRNG) =
	[(p[1] + e * (2rand(rng) - 1), p[2] + e * (2rand(rng) - 1)) for p in points]

"""
	fit_ellipse(points, rng) -> ShapeRect

The ellipse that fits the points `points` (five or more) best by least squares, as OpenCV's `fitEllipse` finds it:
for five points by the direct method of Fitzgibbon, Pilu and Fisher (1999), for more by fitting the general conic and
then its axes about its centre. Where the points leave the fit undetermined (all on a line, say), they are moved at
random by a little, drawn from `rng`, and fitted again. Its angle is that of its height from upright, or 0 when the
ellipse is no wider than tall and level, as OpenCV gives it.
"""
fit_ellipse(points::AbstractVector{<:NTuple{2, Real}}, rng::Random.AbstractRNG) =
	length(points) == 5 ? fit_ellipse_direct(points, rng) : fit_ellipse_general(points, rng)

"""`fitEllipseNoDirect`: the general conic fitted to `points`, then its axes refitted about its centre."""
function fit_ellipse_general(points::AbstractVector{<:NTuple{2, Real}}, rng::Random.AbstractRNG)
	n = length(points)
	(cx, cy), s, scale = ellipse_frame(points)
	pts = [(Float64(x), Float64(y)) for (x, y) in points]
	design(pts) = reduce(vcat, [let px = (p[1] - cx) * scale, py = (p[2] - cy) * scale
		[-px * px -py * py -px * py px py] end for p in pts])
	a = design(pts)
	f = LinearAlgebra.svd(a)
	if f.S[1] * eps(Float32) > f.S[end]
		pts = shaken(pts, s / (2n) * 1e-3, rng)
		a = design(pts)
		f = LinearAlgebra.svd(a)
	end
	g = f \ fill(10000.0, n)
	# the centre, where the conic's derivatives along x and y vanish
	x0, y0 = LinearAlgebra.svd([2g[1] g[3]; g[3] 2g[2]]) \ [g[4], g[5]]
	# its axes again, about that centre
	q = reduce(vcat, [let px = (p[1] - cx) * scale - x0, py = (p[2] - cy) * scale - y0
		[px * px py * py px * py] end for p in pts])
	h = LinearAlgebra.svd(q) \ ones(n)
	theta = -atan(h[3], h[2] - h[1]) / 2
	t = abs(h[3]) > 1e-8 ? h[3] / sin(-2theta) : h[2] - h[1]
	radius(v) = v > 1e-8 ? sqrt(2 / v) : v
	r1, r2 = radius(abs(h[1] + h[2] - t)), radius(abs(h[1] + h[2] + t))
	centre = (x0 / scale + cx, y0 / scale + cy)
	width, height = 2r1 / scale, 2r2 / scale
	angle = 0.0
	if width > height
		width, height = height, width
		angle = 90 + rad2deg(theta)
	end
	angle < -180 && (angle += 360)
	angle > 360 && (angle -= 360)
	(centre, (width, height), angle)
end

"""
`fitEllipseDirect`: the conic of `points` that is an ellipse and fits them best (Fitzgibbon, Pilu and Fisher 1999), in
the form of Halir and Flusser (1998); the points moved a little at random (`rng`) for a second try where the fit is
undetermined, the general fit where it still is.
"""
function fit_ellipse_direct(points::AbstractVector{<:NTuple{2, Real}}, rng::Random.AbstractRNG)
	n = length(points)
	(cx, cy), s, scale = ellipse_frame(points)
	pts = [(Float64(x), Float64(y)) for (x, y) in points]
	for attempt in 1:2
		tried = attempt == 1 ? pts : shaken(pts, s / (2n) * 1e-2, rng)
		d = reduce(vcat, [let px = (p[1] - cx) * scale, py = (p[2] - cy) * scale
			[px * px px * py py * py px py 1.0] end for p in tried])
		scatter = (d' * d) ./ n
		s1, s2, s3 = scatter[1:3, 1:3], scatter[1:3, 4:6], scatter[4:6, 4:6]
		abs(LinearAlgebra.det(s3)) < eps(Float64) && continue
		# the linear terms that best go with each quadratic, and the constraint 4ac - b² = 1 taken in
		linear = -(s3 \ s2')
		m = s1 + s2 * linear
		m = [m[3:3, :] ./ 2; -m[2:2, :]; m[1:1, :] ./ 2]
		vectors = real.(LinearAlgebra.eigen(m).vectors)
		cond = [4 * vectors[1, k] * vectors[3, k] - vectors[2, k]^2 for k in 1:3]
		k = argmax(cond)
		v = vectors[:, k]
		cond[k] > 1e-6 * sum(abs2, v) || continue
		norm = LinearAlgebra.norm(v)
		prod(x -> x < 0 ? -1 : 1, v) <= 0 && (norm = -norm)
		a, b, c = v ./ norm
		dd, e, ff = linear * [a, b, c]
		u1 = c * dd^2 - b * dd * e + a * e^2 + b^2 * ff
		u2 = a * c * ff
		l1 = sqrt(b^2 + (a - c)^2)
		l2 = a + c
		l3 = b^2 - 4a * c
		x0 = (2c * dd - b * e) / l3 / scale + cx
		y0 = (2a * e - b * dd) / l3 / scale + cy
		ra = sqrt(2) * sqrt((u1 - 4u2) / ((l1 - l2) * l3)) / scale
		rb = sqrt(2) * sqrt(-(u1 - 4u2) / ((l1 + l2) * l3)) / scale
		theta = b == 0 ? (a < c ? 0.0 : π / 2) : π / 2 + atan(b, a - c) / 2
		width, height = 2ra, 2rb
		width > height && return ((x0, y0), (height, width), rem(90 + rad2deg(theta), 180))
		return ((x0, y0), (width, height), rem(rad2deg(theta), 180))
	end
	fit_ellipse_general(points, rng)
end

"""
	ellipse_polygon(centre, axes, angle) -> Vector{NTuple{2, Int}}

The polygon of the whole ellipse about `centre` with half-axes `axes`, turned by `angle` degrees (all whole numbers),
a point every degree, as OpenCV's `ellipse2Poly` gives it: each point rounded, a point the same as the one before it
left out; the centre twice when all fall on one point.
"""
function ellipse_polygon(centre::NTuple{2, Int}, axes::NTuple{2, Int}, angle::Int)
	alpha, beta = cosd(angle), sind(angle)
	points = NTuple{2, Int}[]
	for i in 0:360
		x, y = axes[1] * cosd(i), axes[2] * sind(i)
		p = (round(Int, centre[1] + x * alpha - y * beta), round(Int, centre[2] + x * beta + y * alpha))
		(isempty(points) || p != points[end]) && push!(points, p)
	end
	length(points) == 1 ? [centre, centre] : points
end

# --- Polygons meeting ------------------------------------------------------------------------------------------------

"""
	convex_polygons_meet(p, q) -> Bool

Whether the convex polygons `p` and `q` (as (x, y)) share a point, their borders included: whether they share some
area (OpenCV's `intersectConvexConvex`) or else touch, a corner of one within or on the other (`pointPolygonTest`).
Found by separating axes: they meet unless their shadows on some line are apart, and if they are apart on any line,
they are on one across a side of either, or along the line between their middles.
"""
function convex_polygons_meet(p::AbstractVector{<:NTuple{2, Real}}, q::AbstractVector{<:NTuple{2, Real}})
	(isempty(p) || isempty(q)) && return false
	axes = NTuple{2, Float64}[]
	for poly in (p, q), i in eachindex(poly)
		a, b = poly[i], poly[mod1(i + 1, length(poly))]
		dx, dy = Float64(b[1]) - a[1], Float64(b[2]) - a[2]
		(dx == 0 && dy == 0) && continue
		push!(axes, (-dy, dx), (dx, dy))
	end
	between = (mean(first, q) - mean(first, p), mean(last, q) - mean(last, p))
	between == (0.0, 0.0) || push!(axes, between)
	for (ux, uy) in axes
		lo_p, hi_p = extrema(v[1] * ux + v[2] * uy for v in p)
		lo_q, hi_q = extrema(v[1] * ux + v[2] * uy for v in q)
		(hi_p < lo_q || hi_q < lo_p) && return false
	end
	true
end

"""Whether the rectangles `r1` and `r2` meet, their borders included (OpenCV's `rotatedRectangleIntersection`)."""
rectangles_meet(r1::ShapeRect, r2::ShapeRect) = convex_polygons_meet(Seshat.box_points(r1), Seshat.box_points(r2))

# --- Piecewise affine maps -------------------------------------------------------------------------------------------

"""
	delaunay(points) -> Vector{NTuple{3, Int}}

The triangles (indices of `points`) of the Delaunay triangulation of `points` (x, y), by the algorithm of Bowyer and
Watson: the points added one by one to a triangle around them all, each time the triangles whose circumscribed circle
holds the new point taken out and the hole filled by triangles to it; last, the triangles of the outer corners left
out. A point given twice is taken once.
"""
function delaunay(points::AbstractVector{<:NTuple{2, Real}})
	n = length(points)
	xs, ys = Float64[p[1] for p in points], Float64[p[2] for p in points]
	(lo_x, hi_x), (lo_y, hi_y) = extrema(xs), extrema(ys)
	d = 100 * max(hi_x - lo_x, hi_y - lo_y, 1.0)
	cx, cy = (lo_x + hi_x) / 2, (lo_y + hi_y) / 2
	append!(xs, (cx - 2d, cx + 2d, cx))
	append!(ys, (cy - d, cy - d, cy + 2d))
	function circle(a, b, c)
		ax, ay, bx, by, qx, qy = xs[a], ys[a], xs[b], ys[b], xs[c], ys[c]
		den = 2 * (ax * (by - qy) + bx * (qy - ay) + qx * (ay - by))
		ux = ((ax^2 + ay^2) * (by - qy) + (bx^2 + by^2) * (qy - ay) + (qx^2 + qy^2) * (ay - by)) / den
		uy = ((ax^2 + ay^2) * (qx - bx) + (bx^2 + by^2) * (ax - qx) + (qx^2 + qy^2) * (bx - ax)) / den
		(ux, uy, (ax - ux)^2 + (ay - uy)^2)
	end
	triangles = [(n + 1, n + 2, n + 3)]
	circles = [circle(n + 1, n + 2, n + 3)]
	seen = Set{NTuple{2, Float64}}()
	for i in 1:n
		(xs[i], ys[i]) in seen && continue
		push!(seen, (xs[i], ys[i]))
		bad = [k for (k, (ux, uy, r2)) in enumerate(circles) if (xs[i] - ux)^2 + (ys[i] - uy)^2 < r2]
		edges = Dict{NTuple{2, Int}, Int}()
		for k in bad, (a, b) in ((1, 2), (2, 3), (3, 1))
			e = minmax(triangles[k][a], triangles[k][b])
			edges[e] = get(edges, e, 0) + 1
		end
		keep = setdiff(eachindex(triangles), bad)
		triangles, circles = triangles[keep], circles[keep]
		for (e, count) in edges
			count == 1 || continue
			push!(triangles, (e[1], e[2], i))
			push!(circles, circle(e[1], e[2], i))
		end
	end
	[t for t in triangles if all(<=(n), t)]
end

"""The affine map (2 by 3) that takes the corners of the triangle `from` to those of `to`; nothing for a triangle of almost no area."""
function affine_map(from::NTuple{3, NTuple{2, Float64}}, to::NTuple{3, NTuple{2, Float64}})
	area(t) = abs((t[2][1] - t[1][1]) * (t[3][2] - t[1][2]) - (t[2][2] - t[1][2]) * (t[3][1] - t[1][1])) / 2
	(area(from) < 1e-6 || area(to) < 1e-6) && return nothing
	source = [from[1][1] from[2][1] from[3][1]; from[1][2] from[2][2] from[3][2]; 1 1 1]
	target = [to[1][1] to[2][1] to[3][1]; to[1][2] to[2][2] to[3][2]]
	target / source
end

"""Whether the point `p` lies in the triangle `t`, on its sides included."""
function in_triangle(p::NTuple{2, Real}, t::NTuple{3, NTuple{2, Float64}})
	cross(a, b) = (b[1] - a[1]) * (p[2] - a[2]) - (b[2] - a[2]) * (p[1] - a[1])
	d = (cross(t[1], t[2]), cross(t[2], t[3]), cross(t[3], t[1]))
	!(any(<(0), d) && any(>(0), d))
end

"""
A piecewise affine map (`PiecewiseAffineTransform` of homr): the points `source` taken to the points `target`, an
affine map on each triangle of the Delaunay triangulation of `source` (nothing for a triangle of almost no area).
"""
struct PiecewiseAffine
	source::Vector{NTuple{2, Float64}}
	target::Vector{NTuple{2, Float64}}
	triangles::Vector{NTuple{3, Int}}
	maps::Vector{Union{Nothing, Matrix{Float64}}}
end

function PiecewiseAffine(source::AbstractVector{<:NTuple{2, Real}}, target::AbstractVector{<:NTuple{2, Real}})
	s = [Float64.(p) for p in source]
	t = [Float64.(p) for p in target]
	triangles = delaunay(s)
	maps = Union{Nothing, Matrix{Float64}}[affine_map(map(i -> s[i], k), map(i -> t[i], k)) for k in triangles]
	PiecewiseAffine(s, t, triangles, maps)
end

"""The point `p` taken by the map of the first triangle of `source` that holds it; `p` itself where none does."""
function map_point(m::PiecewiseAffine, p::NTuple{2, Real})
	for (k, a) in zip(m.triangles, m.maps)
		(a !== nothing && in_triangle(p, map(i -> m.source[i], k))) || continue
		return (a[1, 1] * p[1] + a[1, 2] * p[2] + a[1, 3], a[2, 1] * p[1] + a[2, 2] * p[2] + a[2, 3])
	end
	(Float64(p[1]), Float64(p[2]))
end

"""The point `p` taken back by the map of the first triangle of `target` that holds it; `p` itself where none does."""
function unmap_point(m::PiecewiseAffine, p::NTuple{2, Real})
	for (k, a) in zip(m.triangles, m.maps)
		(a !== nothing && in_triangle(p, map(i -> m.target[i], k))) || continue
		inverse = inv([a; 0 0 1])
		return (inverse[1, 1] * p[1] + inverse[1, 2] * p[2] + inverse[1, 3], inverse[2, 1] * p[1] + inverse[2, 2] * p[2] + inverse[2, 3])
	end
	(Float64(p[1]), Float64(p[2]))
end

"""The value of `image` (rows by columns) at (`x`, `y`), pixels counted from 0, by bilinear interpolation, the pixels beyond the image taken as `border`."""
function bilinear_at(image::AbstractMatrix{<:Real}, x::Real, y::Real, border::Real)
	rows, cols = size(image)
	x0, y0 = floor(Int, x), floor(Int, y)
	fx, fy = x - x0, y - y0
	value(r, c) = (0 <= r < rows && 0 <= c < cols) ? Float64(image[r + 1, c + 1]) : Float64(border)
	(1 - fy) * ((1 - fx) * value(y0, x0) + fx * value(y0, x0 + 1)) + fy * ((1 - fx) * value(y0 + 1, x0) + fx * value(y0 + 1, x0 + 1))
end

"""
`image` (rows by columns) warped by the piecewise affine map `m`: each triangle of `source` carried to its triangle of
`target`, the pixels of each target triangle (its corners cut to whole pixels and filled as OpenCV's `fillConvexPoly`
fills them) read from `image` by bilinear interpolation, a later triangle written over an earlier one; the pixels in
no triangle, and those read beyond the image, `fill`.
"""
function warp_piecewise(image::AbstractMatrix{<:Real}, m::PiecewiseAffine; fill::Real)
	rows, cols = size(image)
	out = Base.fill(Float64(fill), rows, cols)
	for (k, a) in zip(m.triangles, m.maps)
		a === nothing && continue
		inverse = inv([a; 0 0 1])
		corners = [(trunc(Int, m.target[i][1]), trunc(Int, m.target[i][2])) for i in k]
		left, right = extrema(first, corners)
		top, bottom = extrema(last, corners)
		mask = falses(bottom - top + 1, right - left + 1)
		Seshat.fill_poly!(mask, [(x - left, y - top) for (x, y) in corners], true)
		for c in axes(mask, 2), r in axes(mask, 1)
			mask[r, c] || continue
			x, y = left + c - 1, top + r - 1
			(0 <= x < cols && 0 <= y < rows) || continue
			sx = inverse[1, 1] * x + inverse[1, 2] * y + inverse[1, 3]
			sy = inverse[2, 1] * x + inverse[2, 2] * y + inverse[2, 3]
			out[y + 1, x + 1] = bilinear_at(image, sx, sy, fill)
		end
	end
	out
end
