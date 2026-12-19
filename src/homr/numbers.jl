# License: AGPL-3.0, with the homr app permission.
#
# Ported from homr (https://github.com/liebharc/homr, commit 59b18cc), Copyright Christian Liebhardt and contributors,
# GNU Affero General Public License 3.0, with the homr app permission (LICENSE_EXCEPTION.md of homr):
# homr/number_recognition.py.
#
# The numbers of time signatures and of multi-measure rests. homr's Transformer reads only the beat type of a time
# signature (timeSignature/8) and cannot count the measures of a multi-measure rest; a small network reads a crop of the
# stave around the symbol: the numerator and the denominator of a time signature, and the number above a rest.

# The crop in spaces of the stave: 3 left and right of the symbol, 5 above the top line and 1 below the bottom line,
# at 8 pixels a space
const HOMR_CROP_PX = 8
const HOMR_CROP_WIDTH = 2 * 3 * HOMR_CROP_PX
const HOMR_CROP_ABOVE = 5
const HOMR_CROP_HEIGHT = (HOMR_CROP_ABOVE + 4 + 1) * HOMR_CROP_PX

# The numbers come as digits in slots, set to the right; class 0 of a slot is no digit
const HOMR_DENOMINATORS = (0, 1, 2, 4, 8, 16, 32)   # 0: no time signature
const HOMR_READ_DENOMINATORS = (2, 4, 8, 16)
const HOMR_MIN_PROBABILITY = 0.6   # the probability above which a reading is taken

"""
	load_homr_numbers(folder = joinpath(models_folder(), "homr")) -> ONNXNetwork

homr's network that reads the numbers of time signatures and of multi-measure rests (`numbers_v1`), from its ONNX
file in `folder`, downloaded the first time ([`download_homr`](@ref)): on a crop of a stave, the two digits of a
numerator, the denominator, and the three digits of a count.
"""
function load_homr_numbers(folder::AbstractString = joinpath(models_folder(), "homr"))
	download_homr([:numbers]; folder)
	n = ONNXNetwork(joinpath(folder, HOMR_MODELS[:numbers].file))
	(n.inputs == ["crops"] && sort(n.outputs) == ["count", "denominator", "numerator"]) ||
		error("$(HOMR_MODELS[:numbers].file) is not homr's network of numbers: its inputs are $(n.inputs) and its outputs $(n.outputs).")
	n
end

"""What the network reads on a crop (`Reading`): each number, nothing when it reads none, and the probabilities."""
struct HomrNumberReading
	numerator::Union{Nothing, Int}
	denominator::Union{Nothing, Int}
	count::Union{Nothing, Int}
	probability_time_signature::Float64
	probability_count::Float64
end

"""
`decode_digits`: the number of the digit slots (classes by slots, the probabilities of each slot's classes), and its
probability, the product of each slot's highest; nothing when the slots hold no number: no digit, a slot without a
digit between digits, or a first digit 0.
"""
function homr_decode_digits(p::AbstractMatrix)
	classes = [argmax(view(p, :, s)) - 1 for s in axes(p, 2)]
	probability = prod(Float64(maximum(view(p, :, s))) for s in axes(p, 2))
	digits = [c - 1 for c in classes if c > 0]
	first_digit = findfirst(>(0), classes)
	(isempty(digits) || length(digits) != length(classes) - first_digit + 1 || digits[1] == 0) && return nothing, probability
	foldl((n, d) -> 10n + d, digits; init = 0), probability
end

"""`NumberReader.read`: what the network reads on each crop (columns, rows)."""
function homr_read_crops(net::ONNXNetwork, crops::Vector{Matrix{Float32}})
	isempty(crops) && return HomrNumberReading[]
	out = net("crops" => reshape(stack(crops), HOMR_CROP_WIDTH, HOMR_CROP_HEIGHT, 1, :) ./ 255f0)
	# (classes, slots, crops) and (classes, crops)
	numerators, counts = NNlib.softmax(out["numerator"]; dims = 1), NNlib.softmax(out["count"]; dims = 1)
	denominators = NNlib.softmax(out["denominator"]; dims = 1)
	map(eachindex(crops)) do k
		numerator, p_numerator = homr_decode_digits(view(numerators, :, :, k))
		count, p_count = homr_decode_digits(view(counts, :, :, k))
		d = argmax(view(denominators, :, k))
		denominator = HOMR_DENOMINATORS[d] == 0 ? nothing : HOMR_DENOMINATORS[d]
		HomrNumberReading(numerator, denominator, count, p_numerator * denominators[d, k], p_count)
	end
end

"""
`staff_lines`: the top line and the space of the five lines of a stave nearest the middle of its image, `height`
rows tall: the median height of each line over the places with the most common number of lines.
"""
function homr_staff_lines(s::HomrStave, height::Integer)
	lengths = [length(p.y) for p in s.grid]
	common = minimum(l for l in unique(lengths) if count(==(l), lengths) == maximum(count(==(m), lengths) for m in lengths))
	ys = [median(p.y[k] for p in s.grid if length(p.y) == common) for k in 1:common]
	groups = [ys[i:min(i + 4, common)] for i in 1:5:common]
	group = groups[argmin([abs(mean(g) - height / 2) for g in groups])]
	(top = group[1], unit = median(diff(group)))
end

"""
`crop_at`: the network's crop (48 by 80, columns by rows) of the stave image `image` (width by height) around `x`,
at 8 pixels a space, by bilinear interpolation, white beyond the image.
"""
function homr_number_crop(image::AbstractMatrix{UInt8}, x::Real, lines)
	scale = HOMR_CROP_PX / lines.unit
	rows = transpose(image)
	Float32[bilinear_at(rows, (u - HOMR_CROP_WIDTH / 2) / scale + x, (v - HOMR_CROP_ABOVE * HOMR_CROP_PX) / scale + lines.top, 255)
		for u in 0:HOMR_CROP_WIDTH - 1, v in 0:HOMR_CROP_HEIGHT - 1]
end

const HOMR_BAR_LINE = r"^(barline|doublebarline|bolddoublebarline|repeatStart|repeatEnd|repeatEndStart)$"

homr_is_bar_line(t::HomrToken) = occursin(HOMR_BAR_LINE, t.rhythm)

"""`_is_timed`: a note or a rest that takes time, a grace note not."""
homr_is_timed(t::HomrToken) = homr_is_note_or_rest(t.rhythm) && !occursin('G', t.rhythm)

homr_symbol_x(t::HomrToken) = t.point === nothing ? nothing : t.point[1]

"""`_measures`: the symbols of each measure (their indices), the symbols before the first note or rest left out."""
function homr_number_measures(symbols::Vector{HomrToken})
	measures = [Int[]]
	for (i, t) in enumerate(symbols)
		if homr_is_bar_line(t)
			any(j -> homr_is_timed(symbols[j]), measures[end]) && push!(measures, Int[])
		else
			push!(measures[end], i)
		end
	end
	[m for m in measures if any(j -> homr_is_timed(symbols[j]), m)]
end

"""
`_staff_extent`: the first and the last column of the stave image at which at least three of the five lines have ink
(Otsu's threshold), gaps shorter than a space closed; the whole width when there is none.
"""
function homr_staff_extent(image::AbstractMatrix{UInt8}, lines)
	width, height = size(image)
	threshold = Seshat.otsu_threshold(image)
	rows = [r for r in (round(Int, lines.top + i * lines.unit) for i in 0:4) if 0 <= r < height]
	has = [count(r -> image[x, r + 1] <= threshold, rows) >= 3 for x in 1:width]
	k = max(1, round(Int, lines.unit))
	window(x) = max(1, x - k ÷ 2):min(width, x - k ÷ 2 + k - 1)
	dilated = [any(view(has, window(x))) for x in 1:width]
	closed = [all(view(dilated, window(x))) for x in 1:width]
	xs = findall(closed)
	isempty(xs) ? (0.0, Float64(width)) : (xs[1] - 1.0, xs[end] - 1.0)
end

"""
`measure_intervals`: the columns of each measure, between the bar lines, the start and the end of the stave (a bar
line at the start of a system and pieces narrower than two spaces left out); and whether there are as many as the
Transformer read measures. When the stave starts with a bar line after its clef, as a repeat, nothing comes before it.
"""
function homr_measure_intervals(image::AbstractMatrix{UInt8}, lines, bar_lines::Vector{Float64}, measures::Int, starts_with_bar_line::Bool)
	first, last = homr_staff_extent(image, lines)
	bounds = [b for b in sort(bar_lines) if first + 4lines.unit < b < last - 2lines.unit]
	intervals = [(a, b) for (a, b) in zip([first; bounds], [bounds; last]) if b - a > 2lines.unit]
	starts_with_bar_line && (intervals = intervals[2:end])
	intervals, length(intervals) == measures
end

"""`_measure_bounds`: the columns of a measure, by its number or, when the measures do not match, by where its rest is."""
function homr_measure_bounds(measure::Int, x, intervals, matches::Bool)
	matches && return intervals[measure]
	x === nothing && return nothing
	for (a, b) in intervals
		a <= x <= b && return (a, b)
	end
	nothing
end

homr_measure_length(symbols::Vector{HomrToken}, measure::Vector{Int}) =
	sum((homr_duration(symbols[i]).fraction for i in measure if homr_is_timed(symbols[i])); init = 0 // 1)

homr_is_multirest(rhythm::AbstractString) = startswith(rhythm, "rest_") && endswith(rhythm, "m")

"""
`_full_measure_rest`: when a measure has only rests, the one that fills it: a multi-measure rest, else the longest, if
it is at least a half or as long as a typical measure (the Transformer often reads the bar of a multi-measure rest as
several rests); nothing otherwise.
"""
function homr_full_measure_rest(symbols::Vector{HomrToken}, measure::Vector{Int}, typical)
	timed = [i for i in measure if homr_is_timed(symbols[i])]
	(isempty(timed) || !all(i -> startswith(symbols[i].rhythm, "rest"), timed)) && return nothing
	multirests = [i for i in timed if homr_is_multirest(symbols[i].rhythm)]
	isempty(multirests) || return multirests[1]
	longest = timed[argmax([homr_duration(symbols[i]).fraction for i in timed])]
	duration = homr_duration(symbols[longest]).fraction
	(duration >= 1 // 2 || (typical !== nothing && duration >= typical)) ? longest : nothing
end

"""`_content_start`: the start of a measure after its clef, key and time signature."""
function homr_content_start(symbols::Vector{HomrToken}, measure::Vector{Int}, start::Real, lines)
	xs = [x for i in measure if any(p -> startswith(symbols[i].rhythm, p), ("clef", "keySignature", "timeSignature"))
		for x in (homr_symbol_x(symbols[i]),) if x !== nothing && x > start]
	isempty(xs) ? start : maximum(xs) + 1.5lines.unit
end

function homr_starts_with_bar_line(symbols::Vector{HomrToken})
	for t in symbols
		homr_is_timed(t) && return false
		homr_is_bar_line(t) && return true
	end
	false
end

"""
	homr_read_numbers(net::ONNXNetwork, image, symbols::Vector{HomrToken}, stave::HomrStave) -> Vector{HomrToken}

`read_numbers`: the symbols of a stave image (`image`, width by height, `stave` in its pixels) with the numbers read by
`net`: a time signature given its numerator and denominator when both are read (`timeSignature/8` becomes
`timeSignature6/8`), and a rest with a number above it made a multi-measure rest (`rest_14m`), or a whole-measure rest
(`measureRest`) for 1, the other rests of its measure dropped as misread parts of it. The rests of a grand staff are
not read.
"""
function homr_read_numbers(net::ONNXNetwork, image::AbstractMatrix{UInt8}, symbols::Vector{HomrToken}, stave::HomrStave)
	symbols = copy(symbols)
	lines = homr_staff_lines(stave, size(image, 2))
	times = [(i, x) for (i, t) in enumerate(symbols) if startswith(t.rhythm, "timeSignature/") for x in (homr_symbol_x(t),) if x !== nothing]
	for ((i, _), r) in zip(times, homr_read_crops(net, [homr_number_crop(image, x, lines) for (_, x) in times]))
		if r.numerator !== nothing && r.denominator in HOMR_READ_DENOMINATORS && r.probability_time_signature >= HOMR_MIN_PROBABILITY
			symbols[i] = homr_with(symbols[i]; rhythm = "timeSignature$(r.numerator)/$(r.denominator)")
		end
	end
	stave.grandstaff && return symbols
	measures = homr_number_measures(symbols)
	bar_lines = Float64[b.centre[1] for b in stave.symbols if b isa HomrBarLine]
	intervals, matches = homr_measure_intervals(image, lines, bar_lines, length(measures), homr_starts_with_bar_line(symbols))
	lengths = sort([homr_measure_length(symbols, m) for m in measures if count(i -> homr_is_timed(symbols[i]), m) > 1])
	typical = isempty(lengths) ? nothing : lengths[length(lengths) ÷ 2 + 1]
	rests = Tuple{Int, Int, Union{Nothing, NTuple{2, Float64}}}[]
	others = Dict{Int, Vector{Int}}()
	for (number, measure) in enumerate(measures)
		rest = homr_full_measure_rest(symbols, measure, typical)
		rest === nothing && continue
		bounds = homr_measure_bounds(number, homr_symbol_x(symbols[rest]), intervals, matches)
		bounds === nothing || (bounds = (homr_content_start(symbols, measure, bounds[1], lines), bounds[2]))
		push!(rests, (number, rest, bounds))
		others[rest] = [i for i in measure if i != rest && (startswith(symbols[i].rhythm, "rest") || startswith(symbols[i].rhythm, "chord"))]
	end
	# The attention of rests in a row is imprecise: when two point to the same measure, neither is reliable
	all_bounds = [b for (_, _, b) in rests]
	readable = [(rest, b) for (_, rest, b) in rests if b !== nothing && (matches || count(==(b), all_bounds) == 1)]
	readings = homr_read_crops(net, [homr_number_crop(image, (b[1] + b[2]) / 2, lines) for (_, b) in readable])
	numbers = Dict(rest => r.count for ((rest, _), r) in zip(readable, readings) if r.probability_count >= HOMR_MIN_PROBABILITY)
	dropped = Set{Int}()
	for (_, rest, _) in rests
		number = get(numbers, rest, nothing)
		if number === nothing || number < 1
			# The Transformer tells only that it is a multi-measure rest, not for how many measures
			homr_is_multirest(symbols[rest].rhythm) || continue
			number = 1
		end
		union!(dropped, others[rest])
		symbols[rest] = number == 1 ?
			homr_with(symbols[rest]; rhythm = "measureRest", pitch = HOMR_NONOTE, lift = HOMR_NONOTE, articulation = HOMR_NONOTE, slur = HOMR_NONOTE) :
			homr_with(symbols[rest]; rhythm = "rest_$(number)m")
	end
	[t for (i, t) in enumerate(symbols) if !(i in dropped)]
end
