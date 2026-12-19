# Ported from homr (https://github.com/liebharc/homr, commit 59b18cc), Copyright Christian Liebhardt and contributors,
# GNU Affero General Public License 3.0: homr/staff_detection.py (detect_staff and what it calls), find_peaks.py and
# the staff classes of model.py (Staff, StaffPoint).
#
# The staves of a page from the shapes homr finds on it (homr_symbols): first the anchors, places where five pieces of
# line run side by side across a clef, a key or a bar line; then each stave, the pieces of line joined left and right of
# its anchors; last, the five lines of each stave measured every ten pixels across the page.

# --- Lines and anchors ---------------------------------------------------------------------------------------------

"""What homr compares two shapes by (`AngledBoundingBox.__eq__`): their centre, size and angle."""
homr_key(b::HomrBox) = (b.centre[1] + 0.0, b.centre[2] + 0.0, b.size[1] + 0.0, b.size[2] + 0.0, b.angle + 0.0)

"""`get_center_extrapolated`: the height of the middle of `b` at `x`, along its angle."""
homr_extrapolate(b::HomrBox, x::Real) = (x - b.centre[1]) * tand(b.angle) + b.centre[2]

"""A line of a stave as homr follows it (`StaffLineSegment`): its pieces from left to right and their extent."""
struct HomrLine
	fragments::Vector{HomrBox}
	min_x::Float64
	max_x::Float64
	min_y::Float64
	max_y::Float64
end

function HomrLine(fragments::Vector{HomrBox})
	HomrLine(sort(fragments; by = b -> b.centre[1], alg = MergeSort),
		minimum(b.centre[1] - b.size[1] / 2 for b in fragments), maximum(b.centre[1] + b.size[1] / 2 for b in fragments),
		minimum(b.centre[2] - b.size[2] / 2 for b in fragments), maximum(b.centre[2] + b.size[2] / 2 for b in fragments))
end

"""`StaffLineSegment.merge`: the pieces of `a`, then those of `b` that `a` has not."""
function homr_merge(a::HomrLine, b::HomrLine)
	fragments = copy(a.fragments)
	known = Set(homr_key.(fragments))
	for f in b.fragments
		k = homr_key(f)
		k in known && continue
		push!(fragments, f)
		push!(known, k)
	end
	HomrLine(fragments)
end

"""Whether every piece of `a` is a piece of `b`."""
homr_subset(a::HomrLine, b::HomrLine) = issubset(Set(homr_key.(a.fragments)), Set(homr_key.(b.fragments)))

"""`StaffLineSegment.get_at`: the first piece of `line` that reaches `x`, give or take 10 pixels, or nothing."""
function homr_line_at(line::HomrLine, x::Real)
	for f in line.fragments
		(x >= f.centre[1] - f.size[1] / 2 - 10 && x <= f.centre[1] + f.size[1] / 2 + 10) && return f
	end
	nothing
end

"""`is_overlapping_extrapolated`: whether two pieces of line, carried along their angles, meet halfway between them."""
function homr_extrapolated_overlap(a::HomrBox, b::HomrBox, unit::Real)
	left, right = a.centre[1] > b.centre[1] ? (b, a) : (a, b)
	centre = (left.centre[1] + right.centre[1]) * 0.5
	(centre - left.centre[1] - floor(left.size[1] / 2) > 5unit || right.centre[1] - centre - floor(right.size[1] / 2) > 5unit) &&
		return false
	left_y = (centre - left.centre[1]) * tand(left.angle) + left.centre[2]
	right_y = (centre - right.centre[1]) * tand(right.angle) + right.centre[2]
	abs(left_y - right_y) <= unit / 3
end

"""
`connect_staff_lines`: the pieces of line joined into lines, from left to right, each piece to every line it carries
on, those shorter than a fifth of `unit` left out; the lines from the top by their first piece.
"""
function homr_connect(boxes::Vector{HomrBox}, unit::Real)
	queue = sort(boxes; by = b -> b.centre[1] - b.size[1] / 2, rev = true, alg = MergeSort)
	result = Vector{Vector{HomrBox}}()
	active = Vector{Vector{HomrBox}}()
	cleaned_at = 0.0
	while !isempty(queue)
		current = pop!(queue)
		x = current.centre[1] - current.size[1] / 2
		if x - cleaned_at > 5unit
			filter!(line -> x - (line[end].centre[1] + line[end].size[1] / 2) < 5unit, active)
			cleaned_at = x
		end
		current.size[1] < unit / 5 && continue
		connected = false
		for line in active
			if homr_extrapolated_overlap(line[end], current, unit)
				push!(line, current)
				connected = true
			end
		end
		if !connected
			line = [current]
			push!(result, line)
			push!(active, line)
		end
	end
	[HomrLine(l) for l in sort(result; by = l -> l[1].centre[2], alg = MergeSort)]
end

homr_line_y(line::HomrLine, x::Real) = homr_extrapolate(something(homr_line_at(line, x), line.fragments[1]), x)

"""`are_lines_crossing`: whether two of the lines change places from top to bottom where both run."""
function homr_crossing(lines::Vector{HomrLine})
	for i in eachindex(lines), j in i + 1:length(lines)
		start, stop = max(lines[i].min_x, lines[j].min_x), min(lines[i].max_x, lines[j].max_x)
		start >= stop && continue
		d1 = homr_line_y(lines[i], start) - homr_line_y(lines[j], start)
		d2 = homr_line_y(lines[i], stop) - homr_line_y(lines[j], stop)
		(d1 == 0 || d2 == 0 || (d1 > 0) != (d2 > 0)) && return true
	end
	false
end

"""`are_lines_parallel`: no piece longer than two units turned more than 10 degrees from the mean of all."""
function homr_parallel(lines::Vector{HomrLine}, unit::Real)
	fragments = [f for line in lines for f in line.fragments]
	isempty(fragments) && return false
	average = mean(f.angle for f in fragments)
	!any(abs(f.angle - average) > 10 && f.size[1] > 2unit for f in fragments)
end

"""`begins_or_ends_on_one_staff_line`: whether the middle of `b` lies within a unit of one of the lines."""
function homr_on_a_line(b::HomrBox, lines::Vector{HomrLine}, unit::Real)
	for line in lines
		f = homr_line_at(line, b.centre[1])
		f === nothing && continue
		abs(homr_extrapolate(f, b.centre[1]) - b.centre[2]) < unit && return true
	end
	false
end

"""
A place where homr is sure of a stave (`StaffAnchor`): its five lines, found across `symbol` (a clef, a key or a bar
line), the mean distance between them (`unit`), and the band of the page it may reach with five lines more above and
below (`zone`, from its first row to its last).
"""
struct HomrAnchor
	lines::Vector{HomrLine}
	unit::Float64
	symbol::HomrBox
	min_y::Float64
	max_y::Float64
	zone::NTuple{2, Int}
end

function HomrAnchor(lines::Vector{HomrLine}, symbol::HomrBox)
	ys = sort([homr_extrapolate(line.fragments[1], symbol.centre[1]) for line in lines])
	deltas = [abs(ys[i] - ys[i - 1]) for i in 2:length(ys)]
	unit = isempty(deltas) ? 0.0 : mean(deltas)
	min_y, max_y = minimum(l.min_y for l in lines), maximum(l.max_y for l in lines)
	HomrAnchor(lines, unit, symbol, min_y, max_y, (trunc(Int, min_y - 5unit), trunc(Int, max_y + 5unit)))
end

"""`RotatedBoundingBox.move_to_x_horizontal_by`."""
homr_moved(b::HomrBox, dx::Real) = homr_rectangle(((b.centre[1] + dx, b.centre[2]), b.size, b.angle), b.contour)

"""`RotatedBoundingBox.make_box_taller`."""
homr_taller(b::HomrBox, t::Real) = homr_rectangle((b.centre, (b.size[1], b.size[2] + t), b.angle), b.contour)

"""`is_intersecting`: OpenCV's `rotatedRectangleIntersection` of the two rectangles, as levelled, after the quick test."""
homr_intersecting(a::HomrBox, b::HomrBox) =
	homr_may_touch(a, b) && rectangles_meet((a.centre, a.size, a.angle), (b.centre, b.size, b.angle))

"""
`find_staff_anchors`: for each symbol, and the symbol moved a little left and right (to 80 pixels right of a clef,
whose lines start after it), the pieces of line that cross it lengthened by a quarter of its height; where they join
into five parallel lines that do not cross, an anchor (for a bar line, only if its middle lies on one of them).
"""
function homr_anchors(fragments::Vector{HomrBox}, symbols::Vector{HomrBox}; clefs::Bool)
	result = HomrAnchor[]
	for centre_symbol in symbols
		shifts = clefs ? (-10, 0, 10, 30, 60, 80) : (-10, -5, 0, 5, 10)
		for dx in shifts
			symbol = dx == 0 ? centre_symbol : homr_moved(centre_symbol, dx)
			unit = round(Int, symbol.size[2] / 4)
			taller = homr_taller(symbol, unit)
			crossing = [fragments[i] for i in homr_candidates(fragments, taller) if homr_intersecting(fragments[i], taller)]
			lines = homr_connect(crossing, unit)
			if length(lines) > 5
				lines = [l for l in lines if l.max_x - l.min_x > 2unit]
			end
			length(lines) == 5 || continue
			homr_parallel(lines, unit) || continue
			homr_crossing(lines) && continue
			(clefs || homr_on_a_line(symbol, lines, unit)) || continue
			push!(result, HomrAnchor(lines, symbol))
		end
	end
	result
end

"""`filter_unusual_anchors`: the anchors whose unit lies within three standard deviations of the mean."""
function homr_usual(anchors::Vector{HomrAnchor})
	isempty(anchors) && return anchors
	units = [a.unit for a in anchors]
	centre, deviation = mean(units), std(units; corrected = false)
	[a for a in anchors if !(abs(a.unit - centre) > 3deviation)]
end

# --- Staves from their anchors -------------------------------------------------------------------------------------

"""
A stave as homr first builds it (`RawStaff`): its five lines, the anchors it was built from, and the rectangle of
least area around all the pieces of its lines (`box`).
"""
struct HomrRawStave
	id::Int
	lines::Vector{HomrLine}
	anchors::Vector{HomrAnchor}
	box::HomrBox
	min_x::Float64
	max_x::Float64
	min_y::Float64
	max_y::Float64
end

function HomrRawStave(id::Int, lines::Vector{HomrLine}, anchors::Vector{HomrAnchor})
	points = [p for line in lines for f in line.fragments for p in f.contour]
	box = homr_rectangle(Seshat.min_area_rect(points), points)
	HomrRawStave(id, lines, anchors, box, box.centre[1] - box.size[1] / 2, box.centre[1] + box.size[1] / 2,
		box.centre[2] - box.size[2] / 2, box.centre[2] + box.size[2] / 2)
end

Base.show(io::IO, s::HomrRawStave) = print(io, "HomrRawStave(", s.id, ", ", length(s.anchors), " anchors, ", s.box, ")")

"""`RawStaff.merge` (and `_StaffDraft.merge`): each line of `b` with the pieces of `a`'s added, the anchors of both."""
homr_merge_lines(a::Vector{HomrLine}, b::Vector{HomrLine}) = [homr_merge(b[i], a[i]) for i in eachindex(a)]

"""
`find_raw_staffs_by_connecting_line_fragments`: for each anchor, the pieces of line within its band joined into lines,
each line of the anchor taken as the joined line that holds all its pieces, if only one does; an anchor whose lines
are already those of a stave adds to it.
"""
function homr_raw_staves(anchors::Vector{HomrAnchor}, fragments::Vector{HomrBox})
	drafts = Tuple{Int, Vector{HomrLine}, Vector{HomrAnchor}}[]
	for (id, anchor) in zip(0:length(anchors) - 1, anchors)
		existing = findfirst(d -> any(homr_subset(line, d[2][i]) for (i, line) in enumerate(anchor.lines)), drafts)
		inside = [f for f in fragments if f.centre[2] >= anchor.zone[1] && f.centre[2] <= anchor.zone[2]]
		connected = homr_connect(inside, anchor.unit)
		lines = HomrLine[]
		for line in anchor.lines
			matching = [c for c in connected if homr_subset(line, c)]
			push!(lines, length(matching) == 1 ? matching[1] : line)
		end
		if existing === nothing
			push!(drafts, (id, lines, [anchor]))
		else
			(old_id, old_lines, old_anchors) = drafts[existing]
			deleteat!(drafts, existing)
			push!(drafts, (old_id, homr_merge_lines(old_lines, lines), vcat(old_anchors, [anchor])))
		end
	end
	[HomrRawStave(d...) for d in drafts]
end

"""`remove_duplicate_staffs`: of two staves that overlap, the one with more anchors; of three or more, the first."""
function homr_unique_staves(staves::Vector{HomrRawStave})
	result = HomrRawStave[]
	for stave in staves
		overlapping = [o for o in result if homr_overlapping(stave.box, o.box)]
		if isempty(overlapping)
			push!(result, stave)
			continue
		end
		length(overlapping) >= 2 && continue
		if length(overlapping[1].anchors) < length(stave.anchors)
			k = homr_key(overlapping[1].box)
			result = [s for s in result if homr_key(s.box) != k]
			push!(result, stave)
		end
	end
	result
end

"""`_gap_has_ink`: whether ink (`ink`, rows by columns) lies in at least half the columns between two staves."""
function homr_gap_has_ink(left::HomrRawStave, right::HomrRawStave, ink::AbstractMatrix{Bool})
	x0, x1 = max(trunc(Int, left.max_x), 0), trunc(Int, right.min_x)
	y0 = max(trunc(Int, min(left.min_y, right.min_y)), 0)
	y1 = trunc(Int, max(left.max_y, right.max_y))
	x1 <= x0 && return true
	rows, cols = size(ink)
	ystop = y1 < 0 ? max(rows + y1, 0) : min(y1, rows)
	xstop = min(x1, cols)
	xstop <= x0 && return false                       # no columns between them within the page
	columns = count(x -> any(view(ink, y0 + 1:ystop, x)), x0 + 1:xstop)
	columns / (xstop - x0) >= 0.5
end

"""`_continues`: whether `right` carries `left` on: a gap of at most 15 units, and four of their five lines meeting."""
function homr_continues(left::HomrRawStave, right::HomrRawStave)
	unit = mean([a.unit for a in vcat(left.anchors, right.anchors)])
	gap = right.min_x - left.max_x
	(unit <= 0 || gap < 0 || gap > 15unit) && return false
	meeting = count(zip(left.lines, right.lines)) do (l, r)
		abs(homr_extrapolate(l.fragments[end], l.max_x) - homr_extrapolate(r.fragments[1], r.min_x)) <= unit / 2
	end
	meeting >= 4
end

"""`merge_staffs_in_same_row`: from the left, each stave joined with the first that carries it on with ink between."""
function homr_join_rows(staves::Vector{HomrRawStave}, ink::AbstractMatrix{Bool})
	result = sort(staves; by = s -> s.min_x, alg = MergeSort)
	i = 1
	while i <= length(result)
		j = findfirst(o -> homr_continues(result[i], o) && homr_gap_has_ink(result[i], o, ink), result[i + 1:end])
		if j === nothing
			i += 1
			continue
		end
		right = result[i + j]
		merged = HomrRawStave(result[i].id, homr_merge_lines(result[i].lines, right.lines), vcat(result[i].anchors, right.anchors))
		k = homr_key(right.box)
		deleteat!(result, findfirst(s -> homr_key(s.box) == k, result))
		result[i] = merged
	end
	result
end

# --- Five lines by their pixels ------------------------------------------------------------------------------------

"""
homr's `find_peaks`: the local tops of `x` (the middle of a flat top), at least `height`, standing at least
`prominence` above the higher of the lowest points either side before a higher value, and of those within `distance`
of each other the highest (the first of equal ones). From 0.
"""
function homr_peaks(x::Vector{Float64}; height::Real, distance::Real, prominence::Real)
	n = length(x)
	n < 3 && return Int[]
	peaks = Int[]
	i = 1                                             # from 0, as in homr
	while i < n - 1
		if x[i + 1] > x[i]
			j = i
			while j < n - 1 && x[j + 1] == x[j + 2]
				j += 1
			end
			(j < n - 1 && x[j + 1] > x[j + 2]) && push!(peaks, (i + j) ÷ 2)
			i = j + 1
		elseif x[i + 1] == x[i]
			j = i
			while j < n - 1 && x[j + 1] == x[j + 2]
				j += 1
			end
			(j < n - 1 && x[j + 1] > x[j + 2]) && push!(peaks, (i + j) ÷ 2)
			i = j + 1
		else
			i += 1
		end
	end
	filter!(p -> x[p + 1] >= height, peaks)
	peaks = filter(peaks) do p
		v = x[p + 1]
		left = v
		for k in p - 1:-1:0
			x[k + 1] > v && break
			left = min(left, x[k + 1])
		end
		right = v
		for k in p + 1:n - 1
			x[k + 1] > v && break
			right = min(right, x[k + 1])
		end
		v - max(left, right) >= prominence
	end
	if length(peaks) > 1
		order = sortperm([x[p + 1] for p in peaks]; rev = true)
		keep = Int[]
		for p in peaks[order]
			(isempty(keep) || all(abs(k - p) >= distance for k in keep)) && push!(keep, p)
		end
		peaks = sort(keep)
	end
	peaks
end

"""
`find_horizontal_lines`: the rows of `image` (rows by columns) where lines run, by the number of their pixels, in
groups of five close together.
"""
function homr_horizontal_lines(image::AbstractMatrix{UInt8}, unit::Real)
	counts = [0.0; [Float64(UInt16(count(>(0), view(image, r, :)) % 65536)) for r in axes(image, 1)]; 0.0]
	centre, deviation = mean(counts), std(counts; corrected = false)
	deviation == 0 && return Vector{Int}[]
	norm = [(c - centre) / deviation for c in counts]
	centres = homr_peaks(norm; height = 0.0, distance = 0.7 * unit, prominence = 1) .- 1
	length(centres) < 5 && return Vector{Int}[]
	# filter_line_peaks: the centres in groups, a new group past a gap of one and a half times the usual gap
	gaps = diff(centres)
	k = max(5, round(Int, length(centres) * 0.2))
	max_gap = mean(sort(gaps)[1:min(k, length(gaps))]) * 1.5
	extended = [centres[1] - max_gap - 1; centres]
	groups = Int[]
	group = -1
	for i in 2:length(extended)
		extended[i] - extended[i - 1] > max_gap && (group += 1)
		push!(groups, group)
	end
	[sort(centres[groups .== g]) for g in unique(groups) if count(==(g), groups) == 5]
end

"""
`_find_five_line_groups`: in each band of columns (`zones`, each its first column from 0 and the column after its last), a level rectangle around each group
of five lines, without a border.
"""
function homr_five_line_groups(image::AbstractMatrix{UInt8}, zones::Vector{NTuple{2, Int}}, unit::Real)
	result = HomrBox[]
	for (start, stop) in zones
		for group in homr_horizontal_lines(view(image, :, start + 1:max(stop, start)), unit)
			min_y, max_y = minimum(group), maximum(group)
			cx, cy = start + (stop - start) / 2, (min_y + max_y) / 2
			push!(result, homr_rectangle(((Float64(trunc(Int, cx)), Float64(trunc(Int, cy))),
				(Float64(stop - start), Float64(max_y - min_y)), 0.0), NTuple{2, Int}[]))
		end
	end
	result
end

"""`init_zone`: the columns of each clef, 10 pixels more on its right, those that overlap joined."""
function homr_clef_zones(anchors::Vector{HomrAnchor}, width::Int)
	ranges = [(max(trunc(Int, a.symbol.centre[1] - a.symbol.size[1] / 2), 0),
		min(trunc(Int, a.symbol.centre[1] + a.symbol.size[1] / 2 + 10), width)) for a in anchors]
	result = NTuple{2, Int}[]
	for r in sort(ranges; by = first, alg = MergeSort)
		if !isempty(result) && r[1] < result[end][2]
			result[end] = (result[end][1], r[2])
		else
			push!(result, r)
		end
	end
	result
end

"""`predict_other_anchors_from_clefs`: groups of five lines in the columns of the clefs, away from the clefs found."""
function homr_other_clefs(anchors::Vector{HomrAnchor}, image::AbstractMatrix{UInt8})
	isempty(anchors) && return HomrBox[]
	unit = mean([a.unit for a in anchors])
	[r for r in homr_five_line_groups(image, homr_clef_zones(anchors, size(image, 2)), unit)
		if !any(homr_overlapping(r, a.symbol) for a in anchors)]
end

"""`_main_column`: the medians of the left and right ends of the staves at least three quarters as long as the longest."""
function homr_main_column(extents::Vector{<:NTuple{2, Real}})
	longest = maximum(r - l for (l, r) in extents)
	long = [(l, r) for (l, r) in extents if r - l >= 0.75 * longest]
	(Float64(median([l for (l, _) in long])), Float64(median([r for (_, r) in long])))
end

"""`_share_in_column`: the share of the stave from `left` to `right` within `column`."""
homr_share(left::Real, right::Real, column::NTuple{2, Float64}) =
	right > left ? (min(right, column[2]) - max(left, column[1])) / (right - left) : 0.0

"""
`find_staffs_without_clef`: staves whose clefs and bar lines were missed, found by their lines alone in narrow bands
at a fifth, 35, 50, 65 and 80 hundredths of the width, kept only in the column of the others and where none is.
"""
function homr_staves_without_clef(staves::Vector{HomrRawStave}, clefs::Vector{HomrAnchor}, fragments::Vector{HomrBox},
		image::AbstractMatrix{UInt8})
	(isempty(staves) || isempty(clefs)) && return HomrRawStave[]
	unit = mean([a.unit for a in clefs])
	width = size(image, 2)
	band = max(10, trunc(Int, 2unit))
	zones = [(trunc(Int, f * width), min(width, trunc(Int, f * width) + band)) for f in (0.2, 0.35, 0.5, 0.65, 0.8)]
	boxes = [b for b in homr_five_line_groups(image, zones, unit) if !any(homr_overlapping(b, s.box) for s in staves)]
	anchors = homr_usual(homr_anchors(fragments, boxes; clefs = true))
	candidates = homr_unique_staves(homr_raw_staves(anchors, fragments))
	column = homr_main_column([(s.min_x, s.max_x) for s in staves])
	min_width = (column[2] - column[1]) / 2
	[c for c in candidates if c.max_x - c.min_x >= min_width && homr_share(c.min_x, c.max_x, column) >= 0.9 &&
		!any(homr_overlapping(c.box, s.box) for s in staves)]
end

# --- The five lines every ten pixels -------------------------------------------------------------------------------

"""A place across a stave (`StaffPoint`): the heights of its lines at `x`, their angle, and the mean distance between them."""
struct HomrStavePoint
	x::Float64
	y::Vector{Float64}
	angle::Float64
	unit::Float64
end

HomrStavePoint(x::Real, y::AbstractVector{<:Real}, angle::Real) = HomrStavePoint(Float64(x), Vector{Float64}(y), Float64(angle), mean(diff(y)))

"""A symbol homr places on a stave (`SymbolOnStaff`): a note or a bar line ([`HomrNote`](@ref), [`HomrBarLine`](@ref)), at its `centre`."""
abstract type HomrStaveSymbol end

"""
A stave of a page as homr finds it (`Staff`): its five lines measured every ten pixels across (`grid`), ten for a grand
staff, its extent, the median distance between its lines (`unit`), the symbols placed on it, and whether it is a grand
staff (two staves joined by a brace, `is_grandstaff`).
"""
mutable struct HomrStave
	grid::Vector{HomrStavePoint}
	min_x::Float64
	max_x::Float64
	min_y::Float64
	max_y::Float64
	unit::Float64
	symbols::Vector{HomrStaveSymbol}
	grandstaff::Bool
end

function HomrStave(grid::Vector{HomrStavePoint}; symbols = HomrStaveSymbol[], grandstaff::Bool = false)
	isempty(grid) && throw(ArgumentError("homr finds no place on a stave where all its lines can be measured"))
	HomrStave(grid, grid[1].x, grid[end].x, minimum(minimum(p.y) for p in grid), maximum(maximum(p.y) for p in grid),
		Float64(median([p.unit for p in grid])), HomrStaveSymbol[s for s in symbols], grandstaff)
end

Base.show(io::IO, s::HomrStave) = print(io, "HomrStave(x ", round(s.min_x; digits = 1), " to ", round(s.max_x; digits = 1), ", y ", round(s.min_y; digits = 1),
	" to ", round(s.max_y; digits = 1), ", unit ", round(s.unit; digits = 2), ", ", length(s.grid), " points", s.grandstaff ? ", a grand staff" : "",
	isempty(s.symbols) ? "" : ", $(length(s.symbols)) symbols", ")")

"""
`resample_staff_segment`: the heights of the five lines at each `x`, from the piece of each line there; a line
crowding the next, or more than half a unit from where it was at the last place, is left out and put a unit from its
neighbour, and a place where none is found is skipped.
"""
function homr_resample_segment(anchor::HomrAnchor, stave::HomrRawStave, xs)
	firsts = [line.fragments[1] for line in anchor.lines]
	previous = [homr_extrapolate(f, anchor.symbol.centre[1]) for f in firsts]
	half = 0.5 * anchor.unit
	points = HomrStavePoint[]
	for x in xs
		lines = [homr_line_at(line, x) for line in stave.lines]
		centres = Union{Float64, Nothing}[l === nothing ? nothing : homr_extrapolate(l, x) for l in lines]
		values = [c for c in centres if c !== nothing]
		isempty(values) && continue
		for (i, d) in enumerate(diff(values))
			if d < half
				centres[i] = nothing
				centres[i + 1] = nothing
			end
		end
		for (i, y) in enumerate(previous)
			(centres[i] !== nothing && abs(centres[i] - y) > half) && (centres[i] = nothing)
		end
		last = 0
		for i in [1:length(centres); length(centres):-1:1]
			if centres[i] !== nothing
				last = i
			elseif last >= 1
				centres[i] = centres[last] + anchor.unit * (i - last)
			end
		end
		any(isnothing, centres) && continue
		point = HomrStavePoint(x, Float64[c for c in centres], mean([l.angle for l in lines if l !== nothing]))
		push!(points, point)
		previous = point.y
	end
	points
end

"""The places every `step` from `start`, before `stop`."""
steps_before(start::Int, stop::Int, step::Int) = start:step:(stop - 1)

"""`resample_staff`: the stave measured every ten pixels, from each anchor towards the left and the right."""
function homr_resample(stave::HomrRawStave)
	anchors = sort(stave.anchors; by = a -> a.symbol.centre[1], alg = MergeSort)
	nearest(x) = round(Int, x / 10) * 10
	start = floor(stave.min_x / 10) * 10
	stop = (floor(stave.max_x / 10) + 1) * 10
	grid = HomrStavePoint[]
	x = start
	for (i, anchor) in enumerate(anchors)
		cx = anchor.symbol.centre[1]
		to_left = steps_before(nearest(x), nearest(cx), 10)
		# towards the right, up to halfway to the next anchor, or to the end; the next starts from there
		right_stop = i < length(anchors) ? trunc(Int, (cx + anchors[i + 1].symbol.centre[1]) / 2) : nearest(stop)
		to_right = steps_before(i < length(anchors) ? trunc(Int, cx) : nearest(cx), right_stop, 10)
		x = right_stop
		append!(grid, reverse(homr_resample_segment(anchor, stave, reverse(to_left))))
		append!(grid, homr_resample_segment(anchor, stave, to_right))
	end
	HomrStave(grid)
end

"""`filter_edge_of_vision`: the staves within the page, those short ones at its left or right edge left out."""
function homr_within_page(staves::Vector{HomrStave}, rows::Int, cols::Int)
	isempty(staves) && return staves
	usual = mean([Float64(s.max_x - s.min_x) for s in staves])
	filter(staves) do s
		(s.max_y >= rows || s.min_y < 0) && return false
		short = s.max_x - s.min_x < usual / 2
		!((s.min_x < 0.01 * cols || s.max_x > 0.99 * cols) && short)
	end
end

"""
`filter_neighbor_page`: the staves of the page, those of the left page only when two stand side by side, and those
of a page seen in part left out.
"""
function homr_own_page(staves::Vector{HomrStave})
	isempty(staves) && return staves
	unit = Float64(median([s.unit for s in staves]))
	for split in sort(unique([s.max_x for s in staves]))
		left = [s for s in staves if s.max_x <= split]
		right = [s for s in staves if s.max_x > split]
		(length(left) < 2 || length(right) < 2) && continue
		minimum(s.min_x for s in right) - split < 2unit && continue
		if median([s.max_x - s.min_x for s in left]) >= median([s.max_x - s.min_x for s in right]) / 2
			staves = left
			break
		end
	end
	column = homr_main_column([(s.min_x, s.max_x) for s in staves])
	min_width = (column[2] - column[1]) / 2
	[s for s in staves if s.max_x - s.min_x >= min_width || homr_share(s.min_x, s.max_x, column) >= 0.5]
end

"""
	homr_staves(symbols::HomrSymbols) -> Vector{HomrStave}

The staves of a page from its shapes ([`homr_symbols`](@ref)), from the top, as homr's `detect_staff` finds them:

- anchors where five pieces of stave line cross a clef or key, a group of five lines in the columns of those clefs,
  or a bar line, those whose distance between lines is unusual left out;
- a stave around each anchor, the pieces of line in its band joined into its five lines; of staves that overlap, the
  one with more anchors; a stave split by a long run of symbols joined again;
- staves with no clef or bar line found, by their lines alone, in the column of the others;
- each stave's five lines measured every ten pixels, the staves beyond the page or of a neighbouring page left out.
"""
function homr_staves(s::HomrSymbols)
	clefs = homr_anchors(s.staff_fragments, s.clefs_keys; clefs = true)
	anchors = copy(clefs)
	append!(anchors, homr_anchors(s.staff_fragments, homr_other_clefs(clefs, s.staff); clefs = true))
	append!(anchors, homr_anchors(s.staff_fragments, s.bar_lines; clefs = false))
	anchors = homr_usual(anchors)
	raw = homr_unique_staves(homr_raw_staves(anchors, s.staff_fragments))
	raw = homr_join_rows(raw, (s.staff .> 0) .| (s.symbols .> 0))
	append!(raw, homr_staves_without_clef(raw, clefs, s.staff_fragments, s.staff))
	staves = homr_own_page(homr_within_page([homr_resample(r) for r in raw], size(s.staff)...))
	sort(staves; by = t -> t.min_y, alg = MergeSort)
end

"""
`estimate_unit_size_from_clefs`: the median distance between the lines found across the clefs and keys, for a page
with no noteheads; nothing if none is found.
"""
function homr_unit_from_clefs(fragments::Vector{HomrBox}, clefs_keys::Vector{HomrBox})
	anchors = homr_anchors(fragments, clefs_keys; clefs = true)
	isempty(anchors) ? nothing : Float64(median([a.unit for a in anchors]))
end
