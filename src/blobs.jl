# Ported from scikit-image 0.19.1 (skimage/feature/blob.py: blob_dog and _prune_blobs; skimage/feature/peak.py:
# peak_local_max), BSD 3-Clause License, Copyright the scikit-image team, and from the Gaussian filter of SciPy's
# ndimage (gaussian_filter1d), BSD 3-Clause License, as scikit-image calls it.

"""
SciPy's Gaussian filter of `image` along its side `dims` (1 or 2): weights exp(-x²/2σ²) for x within 4σ (rounded),
summing to 1, the image reflected at its edges (d c b a | a b c d | d c b a).
"""
function gaussian_filter(image::Matrix{Float64}, sigma::Float64, dims::Int)
	radius = floor(Int, 4sigma + 0.5)
	weights = [exp(-0.5 * (k / sigma)^2) for k in -radius:radius]
	weights ./= sum(weights)
	n = size(image, dims)
	reflect(i) = (m = mod(i - 1, 2n); m < n ? m + 1 : 2n - m)
	out = similar(image)
	if dims == 1
		Threads.@threads for y in axes(image, 2)
			for x in 1:n
				s = 0.0
				@inbounds for k in -radius:radius
					s += weights[k + radius + 1] * image[reflect(x + k), y]
				end
				@inbounds out[x, y] = s
			end
		end
	else
		Threads.@threads for y in 1:n
			for x in axes(image, 1)
				s = 0.0
				@inbounds for k in -radius:radius
					s += weights[k + radius + 1] * image[x, reflect(y + k)]
				end
				@inbounds out[x, y] = s
			end
		end
	end
	out
end

gaussian_filter(image::Matrix{Float64}, sigma::Float64) = gaussian_filter(gaussian_filter(image, sigma, 1), sigma, 2)

"""The fraction of the smaller of two disks of radii `r1` and `r2`, their centres `d` apart, that the other covers."""
function disk_overlap(d::Float64, r1::Float64, r2::Float64)
	acos1 = acos(clamp((d^2 + r1^2 - r2^2) / (2d * r1), -1, 1))
	acos2 = acos(clamp((d^2 + r2^2 - r1^2) / (2d * r2), -1, 1))
	area = r1^2 * acos1 + r2^2 * acos2 - 0.5 * sqrt(abs((-d + r2 + r1) * (d - r2 + r1) * (d + r2 - r1) * (d + r2 + r1)))
	area / (π * min(r1, r2)^2)
end

"""
How much two blobs (x, y, σ) overlap, as scikit-image measures it: the space scaled by the larger σ times √2, in which
the larger is a disk of radius 1, the fraction of the smaller that the larger covers.
"""
function blob_overlap(a::NTuple{3, Float64}, b::NTuple{3, Float64})
	a[3] == b[3] == 0 && return 0.0
	largest = max(a[3], b[3])
	r1, r2 = a[3] > b[3] ? (1.0, b[3] / a[3]) : (a[3] / b[3], 1.0)
	d = hypot(a[1] - b[1], a[2] - b[2]) / (largest * sqrt(2))
	d > r1 + r2 && return 0.0
	d <= abs(r1 - r2) && return 1.0
	disk_overlap(d, r1, r2)
end

"""
	gaussian_blobs(image; min_sigma = 1, max_sigma = 50, ratio = 1.6, threshold = 0.5, overlap = 0.5)

The blobs of a grey `image` (width, height) of values from 0 to 1, as scikit-image's `blob_dog` finds them: the image
blurred by Gaussians of σ from `min_sigma`, each `ratio` times the one before, the first past `max_sigma` the last;
the difference of each blur and the next, divided by `ratio` - 1; the places and scales that are the largest of
their 27 neighbours (none outside, where 0 is taken) and above `threshold`, the strongest first; then, of two blobs
whose disks overlap by more than `overlap`, the smaller left out. Each blob is (x, y, σ), x and y from 1.
"""
function gaussian_blobs(image::AbstractMatrix{<:Real}; min_sigma::Real = 1, max_sigma::Real = 50, ratio::Real = 1.6,
		threshold::Real = 0.5, overlap::Real = 0.5)
	ratio > 1 || throw(ArgumentError("The ratio of the Gaussians is $(ratio); it must be above 1."))
	image = Matrix{Float64}(image)
	k = trunc(Int, log(max_sigma / min_sigma) / log(ratio) + 1)
	sigmas = [Float64(min_sigma) * Float64(ratio)^i for i in 0:k]
	w, h = size(image)
	cube = Array{Float64}(undef, w, h, k)
	blurred = gaussian_filter(image, sigmas[1])
	for i in 1:k
		next = gaussian_filter(image, sigmas[i + 1])
		cube[:, :, i] .= (blurred .- next) ./ (ratio - 1)
		blurred = next
	end
	# the largest of each place's neighbours, 0 outside the cube; a cube all of one value has no peak
	neighbours(x, y, s) = maximum(cube[i, j, t] for i in max(1, x - 1):min(w, x + 1), j in max(1, y - 1):min(h, y + 1),
		t in max(1, s - 1):min(k, s + 1))
	edge(x, y, s) = x == 1 || x == w || y == 1 || y == h || s == 1 || s == k
	peaks = Tuple{Int, Int, Int}[]
	trivial = true
	# in NumPy's order of the cube (row, column, scale): y, then x, then the scale
	for y in 1:h, x in 1:w, s in 1:k
		v = cube[x, y, s]
		largest = neighbours(x, y, s)
		edge(x, y, s) && (largest = max(largest, 0.0))
		v == largest || (trivial = false; continue)
		v > threshold && push!(peaks, (x, y, s))
	end
	(trivial || isempty(peaks)) && return NTuple{3, Float64}[]
	strength = [cube[p...] for p in peaks]
	blobs = [(Float64(x), Float64(y), sigmas[s]) for (x, y, s) in peaks[sortperm(strength; rev = true)]]
	# pairs closer than twice the largest σ times √2; of two that overlap too much, the smaller made of σ 0
	reach = 2 * maximum(b[3] for b in blobs) * sqrt(2)
	for i in eachindex(blobs), j in i + 1:lastindex(blobs)
		a, b = blobs[i], blobs[j]
		hypot(a[1] - b[1], a[2] - b[2]) <= reach || continue
		blob_overlap(a, b) > overlap || continue
		if a[3] > b[3]
			blobs[j] = (b[1], b[2], 0.0)
		else
			blobs[i] = (a[1], a[2], 0.0)
		end
	end
	filter(b -> b[3] > 0, blobs)
end
