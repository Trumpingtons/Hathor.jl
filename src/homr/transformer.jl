# License: AGPL-3.0, with the homr app permission.
#
# Part of Hathor's port of homr (github.com/liebharc/homr), Copyright the homr contributors, licensed under the GNU
# Affero General Public License, version 3, with the homr app permission (LICENSE_EXCEPTION.md of homr). The files of
# src/homr are this port and keep that licence; the rest of Hathor is MIT and only calls them. Uses homr
# (https://github.com/liebharc/homr), licensed under AGPL-3.0.
#
# homr model weights by the homr contributors, https://github.com/liebharc/homr, licensed under CC BY-SA 4.0.
#
# homr's Transformer, which reads one stave: its encoder, a ConvNeXt, turns the image of the stave (1280 by 256 pixels)
# into 1280 features, one for each square of 16 by 16 pixels; its decoder, eight blocks of attention, writes the
# stave's symbols one at a time, each a token of six vocabularies (vocabulary.jl). Computed as the ONNX files homr
# publishes compute it (encoder_pytorch_model_617, decoder_pytorch_model_617), read node by node: the decoder's file is
# the one homr reads on a CPU, its weights quantised to 8 bits by ONNX Runtime, so that each of its linear layers
# quantises its input to 8 bits too (DynamicQuantizeLinear) and multiplies integers (MatMulInteger), which Hathor does
# exactly; and the reading, greedy, as homr/transformer/decoder_inference.py does it.

# ---------------------------------------------------------------------------------------------- the quantised layers

"""
A linear layer whose weights ONNX Runtime quantised to 8 bits: its weights (inputs, outputs), integers of zero point 0,
their scale, and its biases, if it has any.
"""
struct HomrLinear
	weights::Matrix{Int8}
	scale::Float32
	bias::Union{Nothing, Vector{Float32}}
end

"""
`x` quantised to 8 bits as ONNX's DynamicQuantizeLinear quantises it, over all of its numbers: its scale, (max − min)
/ 255 of a range widened to hold 0, and each number less the zero point, round(x / scale) in 0:255 less the zero
point, as integers.
"""
function dynamic_quantise(x::AbstractArray{Float32})
	lo, hi = min(0f0, minimum(x)), max(0f0, maximum(x))
	scale = (hi - lo) / 255f0
	# a tensor of zeros only: ONNX would divide by 0; every number is then 0 at any scale
	scale == 0 && return zeros(Int32, size(x)), 1f0
	zero_point = round(clamp(-lo / scale, 0f0, 255f0))
	q = similar(x, Int32)
	@inbounds for i in eachindex(x, q)
		q[i] = Int32(clamp(round(x[i] / scale) + zero_point, 0f0, 255f0) - zero_point)
	end
	q, scale
end

"""The layer `layer` on the vector `x`: x quantised, its product with the weights in integers, scaled, plus the biases."""
function (layer::HomrLinear)(x::Vector{Float32})
	a, scale = dynamic_quantise(x)
	w = layer.weights
	m = scale * layer.scale
	y = Vector{Float32}(undef, size(w, 2))
	Threads.@threads for j in axes(w, 2)
		acc = Int32(0)
		@inbounds @simd for i in eachindex(a)
			acc += a[i] * Int32(w[i, j])
		end
		y[j] = Float32(acc) * m
	end
	layer.bias === nothing || (y .+= layer.bias)
	y
end

"""
The layer `layer` on the columns of `x` (inputs, n), quantised together: the products of integers taken in Float64,
in which they are exact.
"""
function (layer::HomrLinear)(x::Matrix{Float32})
	a, scale = dynamic_quantise(x)
	y = Float32.(transpose(Float64.(layer.weights)) * Float64.(a)) .* (scale * layer.scale)
	layer.bias === nothing || (y .+= layer.bias)
	y
end

# --------------------------------------------------------------------------------------------------------- the model

"""
A layer of the decoder: its kind (`:self`, attention to the symbols written before; `:cross`, attention to the image;
`:feed`, a feed-forward network), the learnt scale it multiplies its normalised input by, and its linear layers: for
`:self`, the queries, keys and values together (`input`) and the output; for `:cross`, the queries (`input`), keys,
values and output; for `:feed`, the two layers of the network.
"""
struct HomrLayer
	kind::Symbol
	scale::Vector{Float32}
	input::HomrLinear
	keys::Union{Nothing, HomrLinear}
	values::Union{Nothing, HomrLinear}
	output::HomrLinear
end

"""
homr's Transformer, read by [`load_homr_transformer`](@ref): the ConvNeXt that encodes the image of a stave, and the
decoder that writes its symbols, with its six vocabularies.
"""
struct HomrTransformer
	stem::Matrix{Float32}
	stem_bias::Vector{Float32}
	stem_norm::SMTNorm
	stages::Vector{ConvNeXtStage}
	projection::Matrix{Float32}          # (512, 384)
	projection_bias::Vector{Float32}
	image_positions::Matrix{Float32}     # (512, 1280): a learnt vector for each square of the image
	embeddings::Vector{Matrix{Float32}}  # rhythm, pitch, lift, articulation, slur: (512, tokens)
	positions::Matrix{Float32}           # (512, 608): a learnt vector for each place in the sequence
	position_scale::Float32
	embedding_norm::SMTNorm
	norm::SMTNorm                        # the normalisation of every layer, of weights 1 and biases 0
	layers::Vector{HomrLayer}
	final_scale::Vector{Float32}
	heads::Vector{HomrLinear}            # rhythm, pitch, lift, articulation, slur, position
	vocabularies::Vector{Vector{String}} # in the order of the heads
	attention_scale::Float32
end

Base.show(io::IO, ::HomrTransformer) = print(io, "HomrTransformer(homr's model 617: a ConvNeXt and 24 decoder layers)")

"""
	load_homr_transformer(folder = joinpath(models_folder(), "homr")) -> HomrTransformer

homr's Transformer, from the ONNX files of its encoder and decoder in `folder`, downloaded the first time
([`download_homr`](@ref)).
"""
function load_homr_transformer(folder::AbstractString = joinpath(models_folder(), "homr"))
	download_homr([:encoder, :decoder]; folder)
	encoder_path = joinpath(folder, HOMR_MODELS[:encoder].file)
	decoder_path = joinpath(folder, HOMR_MODELS[:decoder].file)

	# the encoder: timm's ConvNeXt of 3 stages (96, 192 and 384 channels; 3, 3 and 9 blocks), then a linear layer to 512
	et = onnx_tensors(encoder_path)
	nodes = Seshat.read_onnx(encoder_path).nodes
	tensor(key) = haskey(et, key) ? Array{Float32}(et[key]) : error("$(encoder_path) has no tensor $(key).")
	gemm = Dict(n.inputs[3] => tensor(n.inputs[2]) for n in nodes if n.op == "Gemm")   # weights (out, in), by their bias
	scales = [vec(tensor(i)) for n in nodes if n.op == "Mul" for i in n.inputs if startswith(i, "view")]
	norm(key, epsilon) = SMTNorm(tensor("$(key).weight"), tensor("$(key).bias"), Float32(epsilon))
	stem = permutedims(reshape(tensor("model.stem.0.weight"), 16, 96))
	channels, depths = (96, 192, 384), (3, 3, 9)
	stages = ConvNeXtStage[]
	k = 0
	for (s, c) in enumerate(channels)
		prefix = "model.stages.$(s - 1)"
		if s == 1
			downsample_norm, downsample, downsample_bias = nothing, nothing, nothing
		else
			previous = channels[s - 1]
			downsample_norm = norm("$(prefix).downsample.0", 1e-6)
			w = tensor("$(prefix).downsample.1.weight")   # (2 columns, 2 rows, in, out)
			downsample = permutedims(reshape(permutedims(w, (3, 1, 2, 4)), 4 * previous, c))
			downsample_bias = tensor("$(prefix).downsample.1.bias")
		end
		blocks = map(1:depths[s]) do b
			key = "$(prefix).blocks.$(b - 1)"
			k += 1
			ConvNeXtBlock(reshape(tensor("$(key).conv_dw.weight"), 7, 7, c), tensor("$(key).conv_dw.bias"),
				norm("$(key).norm", 1e-6), gemm["$(key).mlp.fc1.bias"], tensor("$(key).mlp.fc1.bias"),
				gemm["$(key).mlp.fc2.bias"], tensor("$(key).mlp.fc2.bias"), scales[k])
		end
		push!(stages, ConvNeXtStage(downsample_norm, downsample, downsample_bias, blocks))
	end
	k == length(scales) || error("$(encoder_path) has $(length(scales)) layer scales for $(k) blocks.")
	projection, projection_bias = gemm["proj.bias"], tensor("proj.bias")
	image_positions = reshape(tensor("cat"), 512, 1280)

	# the decoder: its linear layers found by the nodes that use them, as ONNX Runtime named them
	dt = onnx_tensors(decoder_path)
	dnodes = Seshat.read_onnx(decoder_path).nodes
	by_name = Dict(n.name => n for n in dnodes)
	by_input = Dict{String, Vector{Seshat.ONNXNode}}()
	for n in dnodes, i in n.inputs
		push!(get!(by_input, i, Seshat.ONNXNode[]), n)
	end
	float(key) = haskey(dt, key) ? Array{Float32}(dt[key]) : error("$(decoder_path) has no tensor $(key).")
	scalar(key) = only(float(key))
	function quantised(node; bias = nothing)
		q = node.inputs[2]
		base = replace(q, r"_quantized$" => "")
		only(dt["$(base)_zero_point"]) == 0 || error("The weights $(base) of $(decoder_path) have a zero point other than 0.")
		HomrLinear(permutedims(dt[q]), scalar("$(base)_scale"), bias === nothing ? nothing : float(bias))
	end
	# the MatMulInteger that multiplies the quantised `input`
	function matmul(input)
		found = [n for n in get(by_input, "$(input)_quantized", Seshat.ONNXNode[]) if n.op == "MatMulInteger"]
		length(found) == 1 || error("$(decoder_path) has $(length(found)) products of $(input).")
		only(found)
	end
	# a product by a Gemm of ONNX Runtime's: the Reshape of `input`, then the product, then the Add of its biases
	function gemm_of(input)
		reshaped = only(n for n in by_input[input] if n.op == "Reshape").outputs[1]
		node = matmul(reshaped)
		add = by_name[replace(node.name, r"_MatMul_quant$" => "_Add")]
		node, add.inputs[2]
	end
	dequantised(key) = (Float32.(dt["$(key)_quantized"]) .- Float32(only(dt["$(key)_zero_point"]))) .* scalar("$(key)_scale")
	embeddings = [dequantised("model.$(name)_emb.emb.weight") for name in ("rhythm", "pitch", "lift", "articulation", "slur")]
	prefix = "/model/attn_layers"
	layers = map(0:23) do l
		normed = "$(prefix)/layers.$(l).0.0/Mul_output_0"
		scale = float(by_name["$(prefix)/layers.$(l).0.0/Mul"].inputs[2])
		if l % 3 == 0
			HomrLayer(:self, scale, quantised(matmul(normed)), nothing, nothing,
				quantised(by_name["$(prefix)/layers.$(l).1/to_out/to_out.0/MatMul_quant"]))
		elseif l % 3 == 1
			HomrLayer(:cross, scale, quantised(by_name["$(prefix)/layers.$(l).1/to_q/MatMul_quant"]),
				quantised(by_name["$(prefix)/layers.$(l).1/to_k/MatMul_quant"]),
				quantised(by_name["$(prefix)/layers.$(l).1/to_v/MatMul_quant"]),
				quantised(by_name["$(prefix)/layers.$(l).1/to_out/to_out.0/MatMul_quant"]))
		else
			first, first_bias = gemm_of(normed)
			second, second_bias = gemm_of("$(prefix)/layers.$(l).1/ff/ff.0/Mul_2_output_0")
			HomrLayer(:feed, scale, quantised(first; bias = first_bias), nothing, nothing, quantised(second; bias = second_bias))
		end
	end
	final = by_name["$(prefix)/final_norm/Mul"]
	reshaped = only(n for n in by_input[final.outputs[1]] if n.op == "Reshape").outputs[1]
	heads_by_bias = Dict{String, HomrLinear}()
	for node in get(by_input, "$(reshaped)_quantized", Seshat.ONNXNode[])
		node.op == "MatMulInteger" || continue
		bias = by_name[replace(node.name, r"_MatMul_quant$" => "_Add")].inputs[2]
		heads_by_bias[bias] = quantised(node; bias)
	end
	heads = [heads_by_bias["model.to_logits_$(name).bias"] for name in ("rhythm", "pitch", "lift", "articulations", "slurs", "position")]
	ln = "$(prefix)/layers.0.0.0/ln"
	HomrTransformer(stem, tensor("model.stem.0.bias"), norm("model.stem.1", 1e-6), stages, projection, projection_bias,
		image_positions, embeddings, dequantised("model.pos_emb.emb.weight"), scalar("/model/pos_emb/Constant_1_output_0"),
		SMTNorm(float("model.post_emb_norm.weight"), float("model.post_emb_norm.bias"), 1f-5),
		SMTNorm(float("$(ln)/Constant_output_0"), float("$(ln)/Constant_1_output_0"), 1f-5), layers, float(final.inputs[2]), heads,
		[homr_rhythms(), homr_pitches(), homr_lifts(), homr_articulations(), homr_slurs(), homr_positions()],
		scalar("$(prefix)/layers.0.1/attend/Constant_output_0"))
end

# ---------------------------------------------------------------------------------------------------------- the image

"""
The image of a stave as homr's Transformer reads it, (1280, 256): grey, each value divided by 255, then less the
mean 0.7931 and divided by the deviation 0.1738 of homr's training images (homr/transformer/staff2score.py). `image`
is a path, or a grey image (width, height) of bytes, or Seshat's (bands, width, height) bytes of a grey image; it
must be 1280 by 256 pixels, the stave on white as homr's page reading places it (homr/staff_parsing.py).
"""
homr_image(path::AbstractString) = homr_image(read_image(path))

function homr_image(image::AbstractArray{UInt8, 3})
	size(image, 1) == 1 || error("An image of $(size(image, 1)) bands; homr's Transformer reads grey images of staves.")
	homr_image(image[1, :, :])
end

function homr_image(image::AbstractMatrix{UInt8})
	size(image) == (1280, 256) || error("An image of $(size(image, 1)) by $(size(image, 2)) pixels; homr's Transformer reads staves of 1280 by 256.")
	(Float32.(image) ./ 255f0 .- 0.7931f0) ./ 0.1738f0
end

# -------------------------------------------------------------------------------------------------------- the encoder

"""The features of a prepared stave (1280, 256): (512, 1280), the squares of 16 by 16 pixels row by row."""
function homr_encode(model::HomrTransformer, image::Matrix{Float32})
	x = patches(reshape(image, 1, size(image)...), model.stem, model.stem_bias, 4)
	normalise!(reshape(x, size(x, 1), :), model.stem_norm)
	for stage in model.stages
		if stage.downsample !== nothing
			normalise!(reshape(x, size(x, 1), :), stage.downsample_norm)
			x = patches(x, stage.downsample, stage.downsample_bias, 2)
		end
		for block in stage.blocks
			block!(x, block)
		end
	end
	features = model.projection * reshape(x, size(x, 1), :)
	features .+= model.projection_bias
	features .+= model.image_positions
	features
end

# -------------------------------------------------------------------------------------------------------- the decoder

"""A layer normalisation of the vector `x`, its mean and variance taken in Float64."""
function layernorm(x::Vector{Float32}, norm::SMTNorm)
	mean = sum(Float64, x) / length(x)
	variance = sum(v -> (v - mean)^2, x) / length(x)
	inverse = 1 / sqrt(variance + norm.epsilon)
	Float32.((x .- mean) .* inverse) .* norm.weight .+ norm.bias
end

"""
The decoder's state for one stave: the keys and values of the symbols written before, for each layer of attention to
them (512, symbols); and for each layer of attention to the image, the keys and values of its 1280 features, and the
key and value that homr adds at each symbol after the first.

homr's decoder_inference.py gives the decoder the features of the image at the first symbol, then only the first of
them (`context[:, :1]`) at each symbol after; ONNX Runtime's attention keeps the keys and values it is given before
and adds the new ones, so that at the symbol t (from 0) the attention to the image has t more keys than the image has
features, each the key of the first feature quantised alone. The state keeps that key and value once, with their
number.
"""
mutable struct HomrState
	self_keys::Vector{Matrix{Float32}}
	self_values::Vector{Matrix{Float32}}
	image_keys::Vector{Matrix{Float32}}
	image_values::Vector{Matrix{Float32}}
	first_keys::Vector{Vector{Float32}}
	first_values::Vector{Vector{Float32}}
	repeats::Int
	length::Int
end

function HomrState(model::HomrTransformer, features::Matrix{Float32})
	cross = [l for l in model.layers if l.kind == :cross]
	first = features[:, 1:1]
	n = size(model.positions, 2)
	selfs = count(l -> l.kind == :self, model.layers)
	HomrState([Matrix{Float32}(undef, 512, n) for _ in 1:selfs], [Matrix{Float32}(undef, 512, n) for _ in 1:selfs],
		[l.keys(features) for l in cross], [l.values(features) for l in cross],
		[vec(l.keys(first)) for l in cross], [vec(l.values(first)) for l in cross], 0, 0)
end

sigmoid(x::Float32) = 1f0 / (1f0 + exp(-x))

"""
Attention of the query `q` (512) to the keys and values (512, n), head by head (8 heads of 64), with `repeats` more
copies of the key and value `extra_key` and `extra_value`: the heads' outputs side by side (512), and the weights each
head gives the first `n` keys (n, 8).
"""
function attend(q::Vector{Float32}, keys::AbstractMatrix{Float32}, values::AbstractMatrix{Float32}, scale::Float32;
		extra_key = nothing, extra_value = nothing, repeats::Int = 0)
	n = size(keys, 2)
	out = Vector{Float32}(undef, 512)
	weights = Matrix{Float32}(undef, n, 8)
	for h in 1:8
		r = (h - 1) * 64 + 1:h * 64
		qh = view(q, r)
		s = view(weights, :, h)
		LinearAlgebra.mul!(s, transpose(view(keys, r, :)), qh)
		s .*= scale
		extra = repeats > 0 ? LinearAlgebra.dot(view(extra_key, r), qh) * scale : -Inf32
		m = max(maximum(s), extra)
		s .= exp.(s .- m)
		e = repeats > 0 ? exp(extra - m) : 0f0
		total = sum(s) + repeats * e
		s ./= total
		o = view(out, r)
		LinearAlgebra.mul!(o, view(values, r, :), s)
		repeats > 0 && (o .+= (repeats * e / total) .* view(extra_value, r))
	end
	out, weights
end

"""
One step of the decoder: the symbol written last (its five tokens, from 0, as homr numbers them) at the place `t`
(from 0), and the state; the scores of the next symbol's six tokens, and the point of the image (x, y, in pixels of
the 1280 by 256 stave) that its attention looks at.
"""
function homr_step!(state::HomrState, model::HomrTransformer, tokens::NTuple{5, Int}, t::Int)
	x = model.embeddings[1][:, tokens[1] + 1] .+ model.embeddings[2][:, tokens[2] + 1]
	for i in 3:5
		x .+= model.embeddings[i][:, tokens[i] + 1]
	end
	residual = layernorm(x .+ model.positions[:, t + 1] .* model.position_scale, model.embedding_norm)
	normed = layernorm(residual, model.norm)
	self, cross = 0, 0
	looked = zeros(Float32, 1280)
	for (l, layer) in enumerate(model.layers)
		h = normed .* layer.scale
		y = if layer.kind == :self
			self += 1
			qkv = layer.input(h)
			state.self_keys[self][:, t + 1] = view(qkv, 513:1024)
			state.self_values[self][:, t + 1] = view(qkv, 1025:1536)
			o, _ = attend(qkv[1:512], view(state.self_keys[self], :, 1:t + 1), view(state.self_values[self], :, 1:t + 1), model.attention_scale)
			gated = layer.output(o)
			gated[1:512] .* sigmoid.(gated[513:1024])
		elseif layer.kind == :cross
			cross += 1
			o, weights = attend(layer.input(h), state.image_keys[cross], state.image_values[cross], model.attention_scale;
				extra_key = state.first_keys[cross], extra_value = state.first_values[cross], repeats = state.repeats)
			# the point the decoder looks at: the attention of its last three layers to the image (l = 17, 20, 23)
			l >= 17 && (looked .+= vec(sum(weights; dims = 2)) ./ 24f0)
			gated = layer.output(o)
			gated[1:512] .* sigmoid.(gated[513:1024])
		else
			a = layer.input(h)
			g = view(a, 2049:4096)
			layer.output(a[1:2048] .* ((g .* (SpecialFunctions.erf.(g ./ 1.4142135f0) .+ 1f0)) .* 0.5f0))
		end
		residual = y .+ residual
		normed = layernorm(residual, model.norm)
	end
	final = normed .* model.final_scale
	scores = [head(final) for head in model.heads]
	# homr's point: the weights, at least 1e-4, to the power 4, then their centre on the grid of 80 by 16 squares
	p = max.(looked, 1f-4) .^ 4
	total = sum(p)
	x_point = sum(p[j] * ((j - 1) % 80 + 0.5f0) for j in 1:1280) / total * 16f0
	y_point = sum(p[j] * ((j - 1) ÷ 80 + 0.5f0) for j in 1:1280) / total * 16f0
	state.repeats = t + 1
	state.length = t + 1
	scores, (x_point, y_point)
end

# ---------------------------------------------------------------------------------------------------------- reading

"""
A symbol of a stave as homr's Transformer writes it: its six tokens (its rhythm, pitch, lift, articulation, slur and
position, as homr's vocabularies name them) and the point of the stave's image (x, y, in pixels of the 1280 by 256
stave) its attention looked at.
"""
struct HomrSymbol
	rhythm::String
	pitch::String
	lift::String
	articulation::String
	slur::String
	position::String
	x::Float32
	y::Float32
end

Base.show(io::IO, s::HomrSymbol) = print(io, join((s.rhythm, s.pitch, s.lift, s.articulation, s.slur, s.position), ' '))

"""
	read_stave(model::HomrTransformer, image; max_length = 608) -> Vector{HomrSymbol}

The symbols of one stave as homr's Transformer reads them: greedily, each token the one of the highest score, until
the rhythm `EOS` or `max_length` symbols, as homr's decoder_inference.py reads. `image` is a path or a grey image of
the stave, 1280 by 256 pixels ([`homr_image`](@ref)).
"""
function read_stave(model::HomrTransformer, image; max_length::Integer = size(model.positions, 2))
	features = homr_encode(model, homr_image(image))
	state = HomrState(model, features)
	tokens = (1, 0, 0, 0, 0)   # BOS, and no note
	symbols = HomrSymbol[]
	for t in 0:min(max_length, size(model.positions, 2)) - 1
		scores, (x, y) = homr_step!(state, model, tokens, t)
		ids = map(s -> argmax(s) - 1, scores)
		ids[1] == 2 && break   # EOS
		v = model.vocabularies
		push!(symbols, HomrSymbol(v[1][ids[1] + 1], v[2][ids[2] + 1], v[3][ids[3] + 1], v[4][ids[4] + 1], v[5][ids[5] + 1],
			v[6][ids[6] + 1], x, y))
		tokens = (ids[1], ids[2], ids[3], ids[4], ids[5])
	end
	symbols
end
