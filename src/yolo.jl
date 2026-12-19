# License: AGPL-3.0.
# Part of Hathor's port of Ultralytics YOLO (github.com/ultralytics/ultralytics, version 8.3.14, the version the
# detectors Hathor reads were saved with: ultralytics/nn/modules/conv.py, block.py and head.py, nn/tasks.py,
# nn/autobackend.py, utils/tal.py, utils/ops.py, data/augment.py and engine/predictor.py), Copyright Ultralytics,
# licensed under the GNU Affero General Public License, version 3. This file is that port and keeps that licence; the
# rest of Hathor is MIT and only calls it. Uses Ultralytics YOLO (https://github.com/ultralytics/ultralytics), licensed
# under AGPL-3.0.
#
# A YOLO detector of Ultralytics, read from the file Ultralytics saves it in (a whole PyTorch model pickled as an
# object, its weights in 16-bit floats), finds the regions of a page and their classes. It is built here from the
# classes and the state of its modules as the file holds them, so that the network is the one the file describes:
# each convolution with its batch normalisation folded into it, as Ultralytics folds them before it predicts, in
# 32-bit floats, as it loads them. A page is scaled to fit 640 pixels, padded to a multiple of 32 with the grey 114, and
# read by the network once; its boxes at the three strides (8, 16 and 32 pixels) are decoded, the overlapping ones of a
# class removed, and the rest placed on the page.

"""A convolution of a YOLO network, its batch normalisation folded in: its kernel (width, height, inputs of a group, outputs), its bias, its stride and padding (width, height), its groups, and whether a SiLU follows it."""
struct YOLOConv
	weight::Array{Float32, 4}
	bias::Vector{Float32}
	stride::NTuple{2, Int}
	pad::NTuple{2, Int}
	groups::Int
	silu::Bool
end

"""Modules applied one after another (PyTorch's `Sequential`)."""
struct YOLOChain
	blocks::Vector{Any}
end

"""Ultralytics' `Bottleneck`: two convolutions, and the input added to their output when `add`."""
struct YOLOBottleneck
	cv1::YOLOConv
	cv2::YOLOConv
	add::Bool
end

"""Ultralytics' `C3` (as `C3k`): the input by `cv1` through the blocks `m`, beside the input by `cv2`, joined by `cv3`."""
struct YOLOC3
	cv1::YOLOConv
	cv2::YOLOConv
	cv3::YOLOConv
	m::YOLOChain
end

"""Ultralytics' `C2f` (as `C3k2`): `cv1`'s output in two halves of `c` channels, the second through each block of `m` in turn, every output joined by `cv2`."""
struct YOLOC2f
	cv1::YOLOConv
	cv2::YOLOConv
	m::Vector{Any}
	c::Int
end

"""Ultralytics' `SPPF`: `cv1`, then three max poolings of a `k` by `k` window one after another, the four joined by `cv2`."""
struct YOLOSPPF
	cv1::YOLOConv
	cv2::YOLOConv
	k::Int
end

"""Ultralytics' `Attention`: queries, keys and values from `qkv`, `heads` heads, each with keys of `key_size` and values of `value_size`, `scale` the factor of their products; a depthwise convolution `pe` of the values added to the attention's output, then `proj`."""
struct YOLOAttention
	qkv::YOLOConv
	proj::YOLOConv
	pe::YOLOConv
	heads::Int
	key_size::Int
	value_size::Int
	scale::Float32
end

"""Ultralytics' `PSABlock`: an attention, then a feed-forward of two convolutions, each added to its input when `add`."""
struct YOLOPSABlock
	attn::YOLOAttention
	ffn::YOLOChain
	add::Bool
end

"""Ultralytics' `C2PSA`: `cv1`'s output in two halves of `c` channels, the second through the attention blocks `m`, the two joined by `cv2`."""
struct YOLOC2PSA
	cv1::YOLOConv
	cv2::YOLOConv
	m::YOLOChain
	c::Int
end

"""PyTorch's `Upsample` to nearest by a whole `scale`."""
struct YOLOUpsample
	scale::Int
end

"""Ultralytics' `Concat`: its inputs joined along their channels."""
struct YOLOConcat end

"""
Ultralytics' `Detect`: for each stride, the branch `box` gives each place 4 distributions over `bins` distances (to
the left, top, right and bottom of its box), the branch `classes` the score of each of the `classes` classes;
`distances` the values of the bins (0 to 15), `strides` the strides of its inputs in pixels.
"""
struct YOLODetect
	box::Vector{YOLOChain}
	classes::Vector{YOLOChain}
	distances::Vector{Float32}
	bins::Int
	strides::Vector{Float32}
end

"""
A layer of a YOLO network: its module, and the layer its input comes from (`-1` the one before, otherwise its number
from 0), or a list of the layers whose outputs it takes together, as Ultralytics' `f`.
"""
struct YOLOLayer
	block::Any
	from::Union{Int, Vector{Int}}
end

"""
	YOLODetector

A detector of Ultralytics YOLO, read by [`load_yolo`](@ref): its layers, the names of its classes (by their number
from 0), the side its pages are scaled to fit (`size`, 640 for the detectors trained at that size), the stride its
pages' sides are padded to a multiple of, and the file it was read from.
"""
struct YOLODetector
	layers::Vector{YOLOLayer}
	names::Vector{String}
	size::Int
	stride::Int
	path::String
end

"""
	YOLOBox

A region a [`YOLODetector`](@ref) finds on a page: the name of its class, the detector's confidence (0 to 1), and its
corners in pixels of the page, from its top left corner: `left` and `top` (inclusive), `right` and `bottom`.
"""
struct YOLOBox
	class::String
	confidence::Float32
	left::Float32
	top::Float32
	right::Float32
	bottom::Float32
end

# --------------------------------------------------------------------------------------------- reading the file

yolo_kind(m::Seshat.PickleObject) = m.callable.name
yolo_modules(m::Seshat.PickleObject) = m.state["_modules"]
yolo_values(t::Seshat.Tensor) = reshape(copy(t.values), reverse(t.shape)...)

# A convolution of PyTorch (Conv2d), with a batch normalisation after it or not (BatchNorm2d), and SiLU or nothing
function yolo_conv(conv::Seshat.PickleObject, norm, silu::Bool)
	s = conv.state
	weight = yolo_values(s["_parameters"]["weight"])
	outputs = size(weight, 4)
	bias = s["_parameters"]["bias"] === nothing ? zeros(Float32, outputs) : copy(s["_parameters"]["bias"].values)
	if norm !== nothing
		# the normalisation folded into the convolution, as Ultralytics' fuse_conv_and_bn folds it
		n = norm.state
		scale = n["_parameters"]["weight"].values ./ sqrt.(n["_buffers"]["running_var"].values .+ Float32(n["eps"]))
		for o in 1:outputs
			view(weight, :, :, :, o) .*= scale[o]
		end
		bias = scale .* (bias .- n["_buffers"]["running_mean"].values) .+ n["_parameters"]["bias"].values
	end
	(sh, sw), (ph, pw) = s["stride"], s["padding"]
	all(==(1), s["dilation"]) || error("A convolution of dilation $(s["dilation"]), which Hathor's YOLO does not read.")
	YOLOConv(weight, bias, (sw, sh), (pw, ph), s["groups"], silu)
end

"""The module `m` of a YOLO network of Ultralytics, as the file holds it, as Hathor's."""
function yolo_block(m::Seshat.PickleObject)
	kind, s = yolo_kind(m), m.state
	if kind in ("Conv", "DWConv")
		mods = yolo_modules(m)
		act = yolo_kind(mods["act"])
		act in ("SiLU", "Identity") || error("A convolution followed by $(act), which Hathor's YOLO does not read.")
		return yolo_conv(mods["conv"], get(mods, "bn", nothing), act == "SiLU")
	elseif kind == "Conv2d"
		return yolo_conv(m, nothing, false)
	elseif kind in ("Sequential", "ModuleList")
		mods = yolo_modules(m)
		return YOLOChain(Any[yolo_block(mods[string(k)]) for k in 0:length(mods) - 1])
	elseif kind == "Bottleneck"
		mods = yolo_modules(m)
		return YOLOBottleneck(yolo_block(mods["cv1"]), yolo_block(mods["cv2"]), s["add"])
	elseif kind in ("C3", "C3k")
		mods = yolo_modules(m)
		return YOLOC3(yolo_block(mods["cv1"]), yolo_block(mods["cv2"]), yolo_block(mods["cv3"]), yolo_block(mods["m"]))
	elseif kind in ("C2f", "C3k2")
		mods = yolo_modules(m)
		return YOLOC2f(yolo_block(mods["cv1"]), yolo_block(mods["cv2"]), yolo_block(mods["m"]).blocks, s["c"])
	elseif kind == "SPPF"
		mods = yolo_modules(m)
		pool = mods["m"].state
		k = pool["kernel_size"]
		(pool["stride"] == 1 && pool["padding"] == k ÷ 2) || error("An SPPF pooling of stride $(pool["stride"]) and padding $(pool["padding"]), which Hathor's YOLO does not read.")
		return YOLOSPPF(yolo_block(mods["cv1"]), yolo_block(mods["cv2"]), k)
	elseif kind == "Attention"
		mods = yolo_modules(m)
		return YOLOAttention(yolo_block(mods["qkv"]), yolo_block(mods["proj"]), yolo_block(mods["pe"]), s["num_heads"],
			s["key_dim"], s["head_dim"], Float32(s["scale"]))
	elseif kind == "PSABlock"
		mods = yolo_modules(m)
		return YOLOPSABlock(yolo_block(mods["attn"]), yolo_block(mods["ffn"]), s["add"])
	elseif kind == "C2PSA"
		mods = yolo_modules(m)
		return YOLOC2PSA(yolo_block(mods["cv1"]), yolo_block(mods["cv2"]), yolo_block(mods["m"]), s["c"])
	elseif kind == "Upsample"
		s["mode"] == "nearest" && s["scale_factor"] == round(s["scale_factor"]) ||
			error("An upsampling by $(s["scale_factor"]) ($(s["mode"])), which Hathor's YOLO does not read.")
		return YOLOUpsample(Int(s["scale_factor"]))
	elseif kind == "Concat"
		s["d"] == 1 || error("A Concat along dimension $(s["d"]), which Hathor's YOLO does not read.")
		return YOLOConcat()
	elseif kind == "Detect"
		get(s, "end2end", false) === true && error("A Detect head of YOLOv10's kind (end2end), which Hathor's YOLO does not read.")
		mods = yolo_modules(m)
		distances = yolo_values(yolo_modules(mods["dfl"])["conv"].state["_parameters"]["weight"])
		return YOLODetect(yolo_block(mods["cv2"]).blocks, yolo_block(mods["cv3"]).blocks, vec(distances), s["reg_max"],
			copy(s["stride"].values))
	end
	error("A module $(m.callable.mod).$(kind), which Hathor's YOLO does not read.")
end

"""
	load_yolo(path) -> YOLODetector

The detector of Ultralytics YOLO that Ultralytics saved to `path` (a `.pt` file: the whole model pickled, as
`model.save` and training write it), read without Python, PyTorch or Ultralytics and none of the file's code run. The
detectors of Ultralytics' versions 8.1 to 8.3 are read (YOLOv8 and YOLO11, of the modules `Conv`, `C2f`, `C3k2`,
`SPPF`, `C2PSA` and `Detect`); its weights, in 16-bit floats, are read as 32-bit floats and each batch
normalisation folded into the convolution before it, as Ultralytics loads a detector to predict.
"""
function load_yolo(path::AbstractString)
	checkpoint = Seshat.read_pytorch_object(path; state = true, halves = true)
	checkpoint isa AbstractDict && haskey(checkpoint, "model") || error("$(path) is not a model saved by Ultralytics: it has no model.")
	model = something(get(checkpoint, "ema", nothing), checkpoint["model"])
	model isa Seshat.PickleObject && model.state !== nothing || error("$(path) holds no model saved whole.")
	s = model.state
	sequence = yolo_modules(yolo_modules(model)["model"])
	layers = YOLOLayer[]
	for k in 0:length(sequence) - 1
		m = sequence[string(k)]
		from = m.state["f"]
		push!(layers, YOLOLayer(yolo_block(m), from isa Integer ? Int(from) : Int.(collect(from))))
	end
	names = s["names"]
	arguments = get(checkpoint, "train_args", Dict{Any, Any}())
	side = get(arguments, "imgsz", 640)
	YOLODetector(layers, [string(names[k]) for k in 0:length(names) - 1], side isa Integer ? side : first(side),
		max(Int(maximum(s["stride"].values)), 32), String(path))
end

# ------------------------------------------------------------------------------------------------------ the network

# SiLU; the sigmoid is that of homr's transformer (src/homr/transformer.jl)
silu(x::Float32) = x / (1f0 + exp(-x))

"""A convolution of an image (width, height, channels)."""
function yolo_run(c::YOLOConv, x::Array{Float32, 3})
	pw, ph = c.pad
	y = NNlib.conv(reshape(x, size(x)..., 1), c.weight; stride = c.stride, pad = (pw, pw, ph, ph), groups = c.groups,
		flipped = true)
	y = reshape(y, size(y, 1), size(y, 2), size(y, 3))
	Threads.@threads for o in axes(y, 3)
		b = c.bias[o]
		if c.silu
			@inbounds for j in axes(y, 2), i in axes(y, 1)
				y[i, j, o] = silu(y[i, j, o] + b)
			end
		else
			@inbounds for j in axes(y, 2), i in axes(y, 1)
				y[i, j, o] += b
			end
		end
	end
	y
end

function yolo_run(c::YOLOChain, x)
	for b in c.blocks
		x = yolo_run(b, x)
	end
	x
end

function yolo_run(b::YOLOBottleneck, x::Array{Float32, 3})
	y = yolo_run(b.cv2, yolo_run(b.cv1, x))
	b.add ? y .+= x : y
end

yolo_run(b::YOLOC3, x::Array{Float32, 3}) = yolo_run(b.cv3, cat(yolo_run(b.m, yolo_run(b.cv1, x)), yolo_run(b.cv2, x); dims = 3))

function yolo_run(b::YOLOC2f, x::Array{Float32, 3})
	y = yolo_run(b.cv1, x)
	parts = Array{Float32, 3}[y[:, :, 1:b.c], y[:, :, b.c + 1:2b.c]]
	for m in b.m
		push!(parts, yolo_run(m, parts[end]))
	end
	yolo_run(b.cv2, cat(parts...; dims = 3))
end

"""The greatest value of each `k` by `k` window of `x` (width, height, channels) centred on each place, at stride 1, the places beyond the image left out (PyTorch's MaxPool2d with a padding of k ÷ 2)."""
function max_pooled(x::Array{Float32, 3}, k::Int)
	w, h, c = size(x)
	r = k ÷ 2
	y = similar(x)
	Threads.@threads for o in 1:c
		@inbounds for j in 1:h, i in 1:w
			best = -Inf32
			for jj in max(1, j - r):min(h, j + r), ii in max(1, i - r):min(w, i + r)
				best = max(best, x[ii, jj, o])
			end
			y[i, j, o] = best
		end
	end
	y
end

function yolo_run(b::YOLOSPPF, x::Array{Float32, 3})
	parts = [yolo_run(b.cv1, x)]
	for _ in 1:3
		push!(parts, max_pooled(parts[end], b.k))
	end
	yolo_run(b.cv2, cat(parts...; dims = 3))
end

function yolo_run(a::YOLOAttention, x::Array{Float32, 3})
	w, h, _ = size(x)
	n = w * h
	kd, vd = a.key_size, a.value_size
	# the channels of each head: its queries, its keys, then its values
	qkv = reshape(yolo_run(a.qkv, x), n, 2kd + vd, a.heads)
	out = Array{Float32}(undef, n, vd, a.heads)
	values = Array{Float32}(undef, n, vd, a.heads)
	for head in 1:a.heads
		q, k, v = qkv[:, 1:kd, head], qkv[:, kd + 1:2kd, head], qkv[:, 2kd + 1:2kd + vd, head]
		# the attention of each place (a row) to every place (the columns), softmax along each row
		scores = (q * transpose(k)) .* a.scale
		scores .-= maximum(scores; dims = 2)
		scores .= exp.(scores)
		scores ./= sum(scores; dims = 2)
		out[:, :, head] = scores * v
		values[:, :, head] = v
	end
	y = reshape(out, w, h, vd * a.heads)
	y .+= yolo_run(a.pe, reshape(values, w, h, vd * a.heads))
	yolo_run(a.proj, y)
end

function yolo_run(b::YOLOPSABlock, x::Array{Float32, 3})
	x = b.add ? x .+ yolo_run(b.attn, x) : yolo_run(b.attn, x)
	b.add ? x .+ yolo_run(b.ffn, x) : yolo_run(b.ffn, x)
end

function yolo_run(b::YOLOC2PSA, x::Array{Float32, 3})
	y = yolo_run(b.cv1, x)
	yolo_run(b.cv2, cat(y[:, :, 1:b.c], yolo_run(b.m, y[:, :, b.c + 1:2b.c]); dims = 3))
end

yolo_run(u::YOLOUpsample, x::Array{Float32, 3}) = repeat(x; inner = (u.scale, u.scale, 1))

yolo_run(::YOLOConcat, xs::Vector) = cat(xs...; dims = 3)

"""
The boxes of the places of the feature maps `xs` (one a stride): (4 + classes, places), each place's box (its centre
and size, in pixels of the image the network read) and the probability of each class, as Ultralytics' `Detect` gives
them, the places of each stride in order, row by row.
"""
function yolo_run(d::YOLODetect, xs::Vector)
	columns = Matrix{Float32}[]
	for (level, x) in enumerate(xs)
		w, h, _ = size(x)
		box = reshape(yolo_run(d.box[level], x), w * h, 4 * d.bins)
		classes = reshape(yolo_run(d.classes[level], x), w * h, :)
		stride = d.strides[level]
		out = Matrix{Float32}(undef, 4 + size(classes, 2), w * h)
		Threads.@threads for p in 1:w * h
			# the place's anchor, the centre of its cell, in cells
			ax, ay = Float32((p - 1) % w) + 0.5f0, Float32((p - 1) ÷ w) + 0.5f0
			distance = zeros(Float32, 4)
			for side in 1:4
				logits = view(box, p, (side - 1) * d.bins + 1:side * d.bins)
				top = maximum(logits)
				total, weighted = 0f0, 0f0
				for (b, l) in enumerate(logits)
					e = exp(l - top)
					total += e
					weighted += e * d.distances[b]
				end
				distance[side] = weighted / total
			end
			x1, y1, x2, y2 = ax - distance[1], ay - distance[2], ax + distance[3], ay + distance[4]
			out[1, p], out[2, p] = (x1 + x2) / 2 * stride, (y1 + y2) / 2 * stride
			out[3, p], out[4, p] = (x2 - x1) * stride, (y2 - y1) * stride
			for c in axes(classes, 2)
				out[4 + c, p] = sigmoid(classes[p, c])
			end
		end
		push!(columns, out)
	end
	reduce(hcat, columns)
end

"""The network of `detector` on `image` (width, height, 3), its RGB values from 0 to 1: (4 + classes, places), as [`YOLODetect`](@ref) gives them."""
function yolo_network(detector::YOLODetector, image::Array{Float32, 3})
	outputs = Vector{Any}(undef, length(detector.layers))
	x = image
	for (k, layer) in enumerate(detector.layers)
		f = layer.from
		input = f isa Int ? (f == -1 ? x : outputs[f + 1]) : Any[j == -1 ? x : outputs[j + 1] for j in f]
		x = yolo_run(layer.block, input)
		outputs[k] = x
	end
	x
end

# ---------------------------------------------------------------------------------------------- the page and boxes

"""
The image `image` (Seshat's bytes, bands by width by height) as the network reads it, (width, height, 3), and the
scale and padding (left, top) it was given: its RGB values (a grey image's value in each of the three, an alpha
dropped), scaled by bilinear interpolation to fit `side` by `side` pixels, its shape kept, each value rounded to a whole
number from 0 to 255 as the bytes of an image are, then padded with the grey 114 to the next multiple of `stride` on
each side, the padding shared between the two edges, and divided by 255: Ultralytics' `LetterBox` with `auto`, as it
prepares a page to predict.
"""
function yolo_letterbox(image::AbstractArray{UInt8, 3}, side::Int, stride::Int)
	bands, w0, h0 = size(image)
	bands in (1, 3, 4) || error("An image of $(bands) bands; Hathor's YOLO reads grey, RGB and RGBA images.")
	r = min(side / h0, side / w0)
	w1, h1 = round(Int, w0 * r), round(Int, h0 * r)
	dw, dh = mod(side - w1, stride) / 2, mod(side - h1, stride) / 2
	left, right, top, bottom = round(Int, dw - 0.1), round(Int, dw + 0.1), round(Int, dh - 0.1), round(Int, dh + 0.1)
	out = fill(114f0 / 255f0, w1 + left + right, h1 + top + bottom, 3)
	for c in 1:3
		band = Float32.(view(image, bands == 1 ? 1 : c, :, :))
		scaled = (w1, h1) == (w0, h0) ? band : smt_scaled(band, w1, h1)
		view(out, left + 1:left + w1, top + 1:top + h1, c) .= round.(clamp.(scaled, 0f0, 255f0)) ./ 255f0
	end
	out, r, (left, top)
end

# The intersection of two boxes (x1, y1, x2, y2) over their union
function box_overlap(a, b)
	w = max(0f0, min(a[3], b[3]) - max(a[1], b[1]))
	h = max(0f0, min(a[4], b[4]) - max(a[2], b[2]))
	inter = w * h
	inter / ((a[3] - a[1]) * (a[4] - a[2]) + (b[3] - b[1]) * (b[4] - b[2]) - inter)
end

"""
	detect_regions(detector, image; confidence = 0.25, overlap = 0.7, max_regions = 300) -> Vector{YOLOBox}

The regions `detector` finds on `image` (a path, or Seshat's bytes of an image), each with its class, its confidence
and its box in pixels of the image, the most confident first, as Ultralytics' `predict` finds them with its defaults:
the page prepared by its letterbox, read once by the network, each place's most probable class kept when its
probability is above `confidence`; of the boxes of a class that overlap by more than `overlap` (their intersection
over their union), only the most confident kept (non-maximum suppression); at most `max_regions`, their corners
placed back on the image and kept within it.
"""
detect_regions(detector::YOLODetector, path::AbstractString; kwargs...) = detect_regions(detector, read_image(path); kwargs...)

function detect_regions(detector::YOLODetector, image::AbstractArray{UInt8, 3}; confidence::Real = 0.25,
		overlap::Real = 0.7, max_regions::Integer = 300)
	_, w0, h0 = size(image)
	input, _, _ = yolo_letterbox(image, detector.size, detector.stride)
	w1, h1 = size(input, 1), size(input, 2)
	output = yolo_network(detector, input)
	classes = size(output, 1) - 4
	classes == length(detector.names) || error("$(detector.path) gives $(classes) classes but names $(length(detector.names)).")
	candidates = Tuple{NTuple{4, Float32}, Float32, Int}[]
	for p in axes(output, 2)
		best, c = findmax(view(output, 5:4 + classes, p))
		best > confidence || continue
		cx, cy, bw, bh = output[1, p], output[2, p], output[3, p] / 2, output[4, p] / 2
		push!(candidates, ((cx - bw, cy - bh, cx + bw, cy + bh), best, c))
	end
	sort!(candidates; by = x -> x[2], rev = true)
	length(candidates) > 30000 && resize!(candidates, 30000)
	# the boxes of each class apart from the others' (Ultralytics offsets them by 7680 pixels a class)
	offset(b, c) = b .+ Float32(7680 * (c - 1))
	kept = Int[]
	removed = falses(length(candidates))
	for i in eachindex(candidates)
		removed[i] && continue
		push!(kept, i)
		a = offset(candidates[i][1], candidates[i][3])
		for j in i + 1:length(candidates)
			removed[j] || box_overlap(a, offset(candidates[j][1], candidates[j][3])) > overlap && (removed[j] = true)
		end
	end
	length(kept) > max_regions && resize!(kept, max_regions)
	# back on the image: the padding taken away, the scale undone, the corners kept within the image
	gain = min(h1 / h0, w1 / w0)
	px, py = round((w1 - w0 * gain) / 2 - 0.1), round((h1 - h0 * gain) / 2 - 0.1)
	map(kept) do i
		(x1, y1, x2, y2), conf, c = candidates[i]
		place(v, pad, limit) = clamp(Float32((v - pad) / gain), 0f0, Float32(limit))
		YOLOBox(detector.names[c], conf, place(x1, px, w0), place(y1, py, h0), place(x2, px, w0), place(y2, py, h0))
	end
end
