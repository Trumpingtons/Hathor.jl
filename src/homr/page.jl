# Ported from homr (https://github.com/liebharc/homr, commit 59b18cc), Copyright Christian Liebhardt and contributors,
# GNU Affero General Public License 3.0: homr/autocrop.py, resize.py and color_adjust.py.
#
# A page as homr prepares it for its segmentation: cut to the sheet of paper, 1920 pixels wide, grey, its contrast
# evened out. homr reads the page with OpenCV, blue first; Hathor holds it red first, and takes the bands in homr's order
# wherever their order changes a result.

"""Light and shadow change the brightness of paper but hardly its colour: mixed daylight and lamplight by this much."""
const HOMR_PAPER_TOLERANCE = 0.07

"""homr's width of a prepared page."""
const HOMR_PAGE_WIDTH = 1920

"""
The colour of each pixel without its brightness, as homr's `_chromaticity` finds it: each band plus 1 over the sum of
the three, in homr's order (blue, green, red).
"""
function homr_chromaticity(b::Integer, g::Integer, r::Integer)
	total = b + g + r + 3
	((b + 1) / total, (g + 1) / total, (r + 1) / total)
end

"""
The median chromaticity of the pixels `pixels` (a list of (blue, green, red)), band by band, as homr's
`np.median(_chromaticity(...), axis=0)` finds it.
"""
function homr_median_chromaticity(pixels::AbstractVector{NTuple{3, UInt8}})
	c = [homr_chromaticity(p...) for p in pixels]
	ntuple(k -> median(v[k] for v in c), 3)
end

"""The sum of the differences of two chromaticities."""
chromaticity_difference(a::NTuple{3, Float64}, b::NTuple{3, Float64}) = sum(abs.(a .- b))

"""The pixels (blue, green, red) of `image` (bands, width, height) in the box of columns `xs` and rows `ys`, row by row."""
homr_pixels(image::AbstractArray{UInt8, 3}, xs, ys) = [(image[3, x, y], image[2, x, y], image[1, x, y]) for y in ys for x in xs]

"""Whether the pixels `pixels` are of the paper's colour, as homr's `_is_paper` finds it: none at all count as paper."""
function homr_is_paper(pixels::AbstractVector{NTuple{3, UInt8}}, paper::NTuple{3, Float64})
	isempty(pixels) && return true
	chromaticity_difference(homr_median_chromaticity(pixels), paper) <= HOMR_PAPER_TOLERANCE
end

"""
homr's `_remove_surroundings`: what is beside the sheet in `crop` (bands, width, height), such as the corners of a desk
beside a turned sheet, painted in the colour of the paper, the sheet itself unchanged. `sheet` is the sheet's border
in `crop` (x, y from 0), `paper` a sample of the paper's pixels (blue, green, red).
"""
function homr_remove_surroundings(crop::Array{UInt8, 3}, sheet::Vector{NTuple{2, Int}}, paper::Vector{NTuple{3, UInt8}})
	_, width, height = size(crop)
	beside = ones(UInt8, height, width)
	Seshat.fill_poly!(beside, Seshat.convex_hull(sheet), 0x00)
	colour = ntuple(k -> median(Float64(p[k]) for p in paper), 3)       # blue, green, red
	chromaticity = homr_median_chromaticity(paper)
	smooth = opencv_blur(crop, 7)
	brightness = 0.25 * ((colour[1] + colour[2] + colour[3]) / 3)
	background = zeros(UInt8, height, width)
	@inbounds for y in 1:height, x in 1:width
		beside[y, x] == 0 && continue
		b, g, r = smooth[3, x, y], smooth[2, x, y], smooth[1, x, y]
		# the colour of dark pixels is noise: ink in a shadow stays
		bright = (Float64(b) + g + r) / 3 > brightness
		bright && chromaticity_difference(homr_chromaticity(b, g, r), chromaticity) > HOMR_PAPER_TOLERANCE &&
			(background[y, x] = 0x01)
	end
	# and the pixels at the edge of the paper, which mix the paper and what is behind it
	background = Seshat.opencv_morphology(background, trues(5, 5), true)
	result = copy(crop)
	paint = (trunc(UInt8, colour[3]), trunc(UInt8, colour[2]), trunc(UInt8, colour[1]))
	@inbounds for y in 1:height, x in 1:width
		(background[y, x] != 0 && beside[y, x] != 0) || continue
		result[1, x, y], result[2, x, y], result[3, x, y] = paint
	end
	result
end

"""
	homr_autocrop(image) -> (page, (x, y))

The sheet of paper of the photograph `image` (bands, width, height), as homr's `autocrop_with_offset` finds it, and
where its top left corner is in `image` (from 0). The sheet is the largest region of pixels no darker than 30 levels
below the commonest blue, once closed by 7 pixels and shrunk by 9; it is cut out with a margin of a hundredth of the
photograph, taken to the photograph's edge on each side where what is beside it has the paper's colour (a shadow), and
what lies beside it is painted in the paper's colour. A photograph in which that region is under a quarter of its
width or height is taken to be all page and given back as it is.
"""
function homr_autocrop(image::Array{UInt8, 3})
	size(image, 1) == 1 && (image = repeat(image, 3))
	_, width, height = size(image)
	grey = Seshat.opencv_grey(image)
	histogram = zeros(Int, 256)
	for v in view(image, 3, :, :)
		histogram[v + 1] += 1
	end
	threshold = argmax(histogram) - 1 - 30
	ink = map(v -> Int(v) > threshold ? 0xff : 0x00, grey)
	morph = Seshat.opencv_morphology(Seshat.opencv_close(ink, trues(7, 7)), trues(9, 9), false)
	largest, sheet = 0.0, nothing
	for contour in opencv_contours(morph; mode = :external)
		area = Seshat.contour_area(contour)
		area > largest && ((largest, sheet) = (area, contour))
	end
	sheet === nothing && return image, (0, 0)
	x, y, w, h = bounding_rect(sheet)
	(w < width * 0.25 || h < height * 0.25) && return image, (0, 0)
	# a sample of the paper is enough to know its colour
	paper = [(image[3, xx, yy], image[2, xx, yy], image[1, xx, yy]) for yy in y + 1:y + h for xx in x + 1:x + w if ink[yy, xx] > 0]
	paper = paper[1:10:end]
	isempty(paper) && return image, (0, 0)
	chromaticity = homr_median_chromaticity(paper)
	# the border was shrunk: a margin keeps the staves at the edge of the paper
	margin = max(5, max(width, height) ÷ 100)
	x0, y0 = max(0, x - margin), max(0, y - margin)
	x1, y1 = min(width, x + w + margin), min(height, y + h + margin)
	# to the photograph's edge on every side where the strip beside the box is paper, the corners left out
	left = homr_is_paper(homr_pixels(image, 1:x0, y0 + 1:y1), chromaticity) ? 0 : x0
	right = homr_is_paper(homr_pixels(image, x1 + 1:width, y0 + 1:y1), chromaticity) ? width : x1
	top = homr_is_paper(homr_pixels(image, x0 + 1:x1, 1:y0), chromaticity) ? 0 : y0
	bottom = homr_is_paper(homr_pixels(image, x0 + 1:x1, y1 + 1:height), chromaticity) ? height : y1
	(left, top, right, bottom) == (0, 0, width, height) && return image, (0, 0)
	crop = image[:, left + 1:right, top + 1:bottom]
	homr_remove_surroundings(crop, [(px - left, py - top) for (px, py) in sheet], paper), (left, top)
end

"""
homr's `resize_image`: `image` (bands, width, height) 1920 pixels wide, its height in proportion, rounded, each band
by Pillow's bicubic `resize`.
"""
function homr_resize(image::Array{UInt8, 3})
	bands, width, height = size(image)
	width == HOMR_PAGE_WIDTH && return image
	h = round(Int, height * (HOMR_PAGE_WIDTH / width))
	out = Array{UInt8}(undef, bands, HOMR_PAGE_WIDTH, h)
	for b in 1:bands
		out[b, :, :] = Seshat.resize(image[b, :, :], HOMR_PAGE_WIDTH, h; filter = :bicubic)
	end
	out
end

"""A page as homr prepares it for its segmentation: see [`homr_page`](@ref)."""
struct HomrPage
	grey::Matrix{UInt8}
	colour::Array{UInt8, 3}
	offset::NTuple{2, Int}
	cropped::NTuple{2, Int}
end

Base.show(io::IO, p::HomrPage) =
	print(io, "HomrPage(", size(p.grey, 1), "×", size(p.grey, 2), ", cut at ", p.offset, " to ", p.cropped[1], "×", p.cropped[2], ")")

"""
	homr_page(image) -> HomrPage

A photograph or scan of a page (a path, or Seshat's (bands, width, height) bytes) as homr prepares it for its
segmentation (`load_and_preprocess_predictions` in homr/main.py): cut to the sheet of paper ([`homr_autocrop`](@ref)),
1920 pixels wide ([`homr_resize`](@ref)), grey and its contrast evened out by OpenCV's CLAHE, of a clip of 1 over tiles
of 8 by 8 (homr's `apply_clahe`). It holds the page in grey (`grey`, width by height, for [`segment_page`](@ref)) and in
colour (`colour`), where the cut began in the photograph (`offset`, from 0) and its size (`cropped`), to take places on
the page back to the photograph.
"""
homr_page(path::AbstractString) = homr_page(read_image(path))

function homr_page(image::AbstractArray{UInt8, 3})
	cropped, offset = homr_autocrop(Array(image))
	colour = homr_resize(cropped)
	grey = opencv_clahe(permutedims(Seshat.opencv_grey(colour)))
	HomrPage(grey, colour, offset, (size(cropped, 2), size(cropped, 3)))
end
