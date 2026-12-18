# License: AGPL-3.0, with the homr app permission.
#
# Part of Hathor's port of homr (github.com/liebharc/homr), Copyright the homr contributors, licensed under the GNU
# Affero General Public License, version 3, with the homr app permission (LICENSE_EXCEPTION.md of homr). The files of
# src/homr are this port and keep that licence; the rest of Hathor is MIT and only calls them. Uses homr
# (https://github.com/liebharc/homr), licensed under AGPL-3.0.
#
# homr model weights by the homr contributors, https://github.com/liebharc/homr, licensed under CC BY-SA 4.0.
#
# homr's segmentation network, which says of each pixel of a page what it belongs to: a stave line, a notehead, a
# stem or a rest, a clef or a key signature, another symbol, or nothing. A U-Net on a ResNet-18 (the
# segmentation_models_pytorch Unet the ONNX file segnet_308 was exported from, its batch normalisations folded into
# its convolutions): the ResNet makes the image smaller five times, halving it each time, and the decoder makes it
# larger again five times, each time adding the ResNet's map of the same size. homr runs it on squares of 320 by 320
# pixels of the page (homr/segmentation/inference_segnet.py), which Hathor does in the same way.

"""The classes of homr's segmentation network, in the order of its outputs: 0 is the background."""
const HOMR_CLASSES = (:background, :stems_rests, :noteheads, :clefs_keys, :staff, :symbols)

"""A convolution of homr's segmentation network: its weights (width, height, inputs, outputs), biases, stride and padding."""
struct HomrConv
	weight::Array{Float32, 4}
	bias::Vector{Float32}
	stride::Int
	pad::Int
end

(c::HomrConv)(x::Array{Float32, 4}) =
	NNlib.conv(x, c.weight; stride = c.stride, pad = c.pad, flipped = true) .+ reshape(c.bias, 1, 1, :, 1)

"""A basic block of the ResNet: two convolutions of 3 by 3, and the input added, through a convolution of 1 by 1 when the block halves the image."""
struct HomrBlock
	first::HomrConv
	second::HomrConv
	downsample::Union{Nothing, HomrConv}
end

function (b::HomrBlock)(x::Array{Float32, 4})
	y = b.second(NNlib.relu.(b.first(x)))
	y .+= b.downsample === nothing ? x : b.downsample(x)
	NNlib.relu.(y)
end

"""
homr's segmentation network, read by [`load_homr_segnet`](@ref): the means and deviations it normalises a page's
three channels by, the ResNet-18 (its first convolution and its eight blocks), the decoder's five pairs of
convolutions, and its last convolution, to the six classes of [`HOMR_CLASSES`](@ref).
"""
struct HomrSegnet
	mean::Vector{Float32}
	deviation::Vector{Float32}
	stem::HomrConv
	blocks::Vector{HomrBlock}
	decoder::Vector{NTuple{2, HomrConv}}
	head::HomrConv
	window::Int
end

Base.show(io::IO, ::HomrSegnet) = print(io, "HomrSegnet(homr's segnet 308: a U-Net on a ResNet-18, 6 classes)")

"""
	load_homr_segnet(folder = joinpath(models_folder(), "homr")) -> HomrSegnet

homr's segmentation network, from its ONNX file in `folder`, downloaded the first time ([`download_homr`](@ref)).
"""
function load_homr_segnet(folder::AbstractString = joinpath(models_folder(), "homr"))
	download_homr([:segnet]; folder)
	path = joinpath(folder, HOMR_MODELS[:segnet].file)
	t = onnx_tensors(path)
	nodes = Seshat.read_onnx(path).nodes
	convs = Dict(n.inputs[2] => n for n in nodes if n.op == "Conv")
	function conv(name)
		node = convs["$(name).weight"]
		stride, pad = node.ints["strides"], node.ints["pads"]
		allequal(stride) && allequal(pad) || error("The convolution $(name) of $(path) has strides $(stride) and pads $(pad).")
		HomrConv(Array{Float32}(t[node.inputs[2]]), vec(Array{Float32}(t[node.inputs[3]])), first(stride), first(pad))
	end
	blocks = HomrBlock[]
	for layer in 1:4, b in 0:1
		key = "model.encoder.layer$(layer).$(b)"
		downsample = haskey(convs, "$(key).downsample.0.weight") ? conv("$(key).downsample.0") : nothing
		push!(blocks, HomrBlock(conv("$(key).conv1"), conv("$(key).conv2"), downsample))
	end
	decoder = [(conv("model.decoder.blocks.$(k).conv1.0"), conv("model.decoder.blocks.$(k).conv2.0")) for k in 0:4]
	HomrSegnet(vec(Array{Float32}(t["mean"])), vec(Array{Float32}(t["std"])), conv("model.encoder.conv1"), blocks, decoder,
		conv("model.segmentation_head.0"), 320)
end

"""
The classes of the pixels of one square of a page, `tile` (window, window) of grey values: the class (0 to 5, as
[`HOMR_CLASSES`](@ref) orders them) of the highest score at each pixel, the first of equal scores.
"""
function segment_tile(model::HomrSegnet, tile::AbstractMatrix{Float32})
	w, h = size(tile)
	x = Array{Float32, 4}(undef, w, h, 3, 1)
	for c in 1:3
		x[:, :, c, 1] .= (tile .- model.mean[c]) ./ model.deviation[c]
	end
	# the ResNet: the maps of each size, kept for the decoder
	s1 = NNlib.relu.(model.stem(x))                               # 1/2
	y = NNlib.maxpool(s1, (3, 3); stride = 2, pad = 1)            # 1/4
	skips = [s1]
	for (i, block) in enumerate(model.blocks)
		y = block(y)
		iseven(i) && i < 8 && push!(skips, y)                     # after each layer but the last: 1/4, 1/8, 1/16
	end
	for (k, (first, second)) in enumerate(model.decoder)
		y = NNlib.upsample_nearest(y, (2, 2))
		k <= 4 && (y = cat(y, skips[5 - k]; dims = 3))
		y = NNlib.relu.(second(NNlib.relu.(first(y))))
	end
	scores = model.head(y)
	classes = Matrix{UInt8}(undef, w, h)
	for j in 1:h, i in 1:w
		best, class = scores[i, j, 1, 1], 0
		for c in 2:size(scores, 3)
			scores[i, j, c, 1] > best && ((best, class) = (scores[i, j, c, 1], c - 1))
		end
		classes[i, j] = class
	end
	classes
end

"""
	segment_page(model::HomrSegnet, page::AbstractMatrix{UInt8}; step = 320) -> Matrix{UInt8}

The class of each pixel of a grey page (width, height), as homr's segmentation computes it
(homr/segmentation/inference_segnet.py, with the step of 320 pixels homr/main.py gives it): the network on squares of
320 by 320 pixels, `step` pixels apart, the last of each row and column moved back to end at the page's edge, and
padded with white where the page is smaller; where squares overlap, the classes are averaged as numbers and the
average cut to an integer, as homr does. The classes are those of [`HOMR_CLASSES`](@ref), from 0. homr gives it the
page cropped to the sheet, 1920 pixels wide, its contrast evened out (CLAHE).
"""
function segment_page(model::HomrSegnet, page::AbstractMatrix{UInt8}; step::Integer = model.window)
	width, height = size(page)
	n = model.window
	total = zeros(Float32, width, height)
	weight = zeros(Float32, width, height)
	tile = Matrix{Float32}(undef, n, n)
	for iy in 0:step:max(height, n) - 1, ix in 0:step:max(width, n) - 1
		y, x = min(iy, height - n), min(ix, width - n)
		fill!(tile, 255f0)
		y0, x0 = max(y, 0), max(x, 0)
		y1, x1 = min(y + n, height), min(x + n, width)
		tile[1:x1 - x0, 1:y1 - y0] .= view(page, x0 + 1:x1, y0 + 1:y1)
		classes = segment_tile(model, tile)
		total[x0 + 1:x1, y0 + 1:y1] .+= view(classes, 1:x1 - x0, 1:y1 - y0)
		weight[x0 + 1:x1, y0 + 1:y1] .+= 1f0
	end
	weight[weight .== 0] .= 1f0
	UInt8.(trunc.(Int, total ./ weight))
end
