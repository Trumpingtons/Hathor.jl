# Follows OpenCV 5.1 (modules/geometry/src/shapedescr.cpp, intersection.cpp and geometry.cpp, and
# modules/imgproc/src/drawing.cpp), Apache License 2.0.
#
# The shapes homr finds around the pieces of a page, beyond those Seshat gives (`Seshat.convex_hull`,
# `Seshat.min_area_rect`, `Seshat.box_points`): the ellipse that fits a border best, the polygon of an ellipse, and
# whether two convex polygons meet, as OpenCV's `fitEllipse`, `ellipse2Poly`, `intersectConvexConvex`,
# `pointPolygonTest` and `rotatedRectangleIntersection` define them, computed in Julia's own arithmetic.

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
