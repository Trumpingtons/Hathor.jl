# The Sheet Music Transformer (SMT) and SMT++, ported from the code of their authors (github.com/antoniorv6/SMT, at the
# commit 20d8240: smt_model/modeling_smt.py and the ConvNeXt of Hugging Face's Transformers it builds on), Copyright
# Antonio Ríos-Vila, MIT License. Ríos-Vila, Calvo-Zaragoza and Paquet (2024), the SMT; Ríos-Vila, Calvo-Zaragoza, Rizo
# and Paquet (2025), SMT++, which reads a whole page of piano music.
#
# An image of a score goes through a ConvNeXt (three stages of 64, 128 and 256 channels, 3, 3 and 9 blocks), which turns
# it into a grid of 256 numbers for each 16 by 16 pixels; a Transformer decoder of 8 layers then writes the score's
# tokens one by one, each from the tokens before it and from the grid, until it writes `<eos>`. The decoder's keys over
# the grid carry its 2D positional encoding and its values do not, as in the authors' code.
#
# Layouts: an image is a (width, height) matrix; the encoder's features are (channels, width, height), each pixel's
# channels together; the decoder's are (256, positions). A tensor of PyTorch, (rows, ..., columns) row by row, is read
# as the same values in the reverse order of its dimensions.

"""A model of the SMT family: where its files come from, pinned to a commit, and how its images are prepared."""
struct SMTSource
	repository::String
	commit::String
	files::Vector{Pair{String, String}}
	reduce_ratio::Float64
end

"""
The models of the SMT family Hathor reads, by name. `:smt_fp_grandstaff`, SMT++ trained on FP-GrandStaff (pages of
piano music engraved by Verovio), at the commit 6f8d5c0 of `huggingface.co/PRAIG/smt-fp-grandstaff`, MIT License; its
pages are read at their size (the `reduce_ratio` of 1.0 of its fine-tuning).
"""
const SMT_MODELS = Dict(
	:smt_fp_grandstaff => SMTSource("PRAIG/smt-fp-grandstaff", "6f8d5c093d218a71117ef51492efc2952adcc217",
		["config.json" => "5327ddb41605a81d95a974a54d3f8c0f748d30f1b10cfba3afbd292ebc7b36da",
		 "model.safetensors" => "3b72668235c0519e2258739c736dd97d9e0d4226dbd628eec7891085a3f4c7e2"], 1.0),
)

"""
The folder Hathor keeps its models in: the one `ENV["HATHOR_MODELS"]` names, or else `models` in Hathor's scratch
space of the Julia depot.
"""
models_folder() = get(ENV, "HATHOR_MODELS", joinpath(first(DEPOT_PATH), "scratchspaces", "518ed302-6cf1-4545-ac67-3953a346a5d4", "models"))

"""
	download_smt(name = :smt_fp_grandstaff; folder = joinpath(models_folder(), ...)) -> folder

The files of the model `name` of [`SMT_MODELS`](@ref), downloaded from Hugging Face at their commit into `folder` unless
they are there already, each checked by its SHA-256.
"""
function download_smt(name::Symbol = :smt_fp_grandstaff; folder::AbstractString = joinpath(models_folder(), replace(String(name), '_' => '-')))
	haskey(SMT_MODELS, name) || throw(ArgumentError("Hathor has no SMT model named $(name); it has $(join(sort!(collect(keys(SMT_MODELS))), ", "))."))
	source = SMT_MODELS[name]
	mkpath(folder)
	for (file, sha) in source.files
		path = joinpath(folder, file)
		isfile(path) && bytes2hex(open(SHA.sha256, path)) == sha && continue
		url = "https://huggingface.co/$(source.repository)/resolve/$(source.commit)/$(file)"
		Downloads.download(url, path; headers = ["User-Agent" => "Hathor.jl (https://github.com/Trumpingtons/Hathor.jl)"])
		bytes2hex(open(SHA.sha256, path)) == sha || error("$(file) of $(source.repository) downloaded with a SHA-256 other than $(sha).")
	end
	folder
end

"""A layer normalisation: its weights and biases, and its ε."""
struct SMTNorm
	weight::Vector{Float32}
	bias::Vector{Float32}
	epsilon::Float32
end

"""A block of the ConvNeXt: a 7 by 7 convolution of each channel, a normalisation, two linear layers with GELU between, and a scale."""
struct ConvNeXtBlock
	depthwise::Array{Float32, 3}   # (7, 7, channels): a kernel for each channel
	depthwise_bias::Vector{Float32}
	norm::SMTNorm
	expand::Matrix{Float32}        # (4 channels, channels)
	expand_bias::Vector{Float32}
	contract::Matrix{Float32}      # (channels, 4 channels)
	contract_bias::Vector{Float32}
	scale::Vector{Float32}
end

"""A stage of the ConvNeXt: its downsampling (a normalisation, then a 2 by 2 convolution of stride 2), if it has one, then its blocks."""
struct ConvNeXtStage
	downsample_norm::Union{Nothing, SMTNorm}
	downsample::Union{Nothing, Matrix{Float32}}  # (out channels, 4 in channels), by (channel, column, row) of the 2 by 2 patch
	downsample_bias::Union{Nothing, Vector{Float32}}
	blocks::Vector{ConvNeXtBlock}
end

"""An attention of the decoder: its projections of queries, keys, values and output, each (256, 256), with biases."""
struct SMTAttention
	query::Matrix{Float32}
	query_bias::Vector{Float32}
	key::Matrix{Float32}
	key_bias::Vector{Float32}
	value::Matrix{Float32}
	value_bias::Vector{Float32}
	output::Matrix{Float32}
	output_bias::Vector{Float32}
end

"""A layer of the decoder: attention to the tokens before, attention to the image, a feed-forward network, each followed by a normalisation."""
struct SMTDecoderLayer
	self_attention::SMTAttention
	cross_attention::SMTAttention
	norms::NTuple{3, SMTNorm}
	feed::Matrix{Float32}
	feed_bias::Vector{Float32}
	back::Matrix{Float32}
	back_bias::Vector{Float32}
end

"""
A model of the SMT family, read by [`load_smt`](@ref): the ConvNeXt that encodes the image and the decoder that writes
its tokens, with its vocabulary (`vocabulary[id + 1]` is the token `id`) and the limits it was built with: images of at
most `max_height` by `max_width` pixels, read into at most `max_length` tokens.
"""
struct SMTModel
	stem::Matrix{Float32}          # (64, 16): the 4 by 4 patches, by column then row, to 64 channels
	stem_bias::Vector{Float32}
	stem_norm::SMTNorm
	stages::Vector{ConvNeXtStage}
	embedding::Matrix{Float32}     # (256, vocabulary)
	layers::Vector{SMTDecoderLayer}
	projection::Matrix{Float32}    # (vocabulary, 256)
	projection_bias::Vector{Float32}
	vocabulary::Vector{String}
	bos::Int
	eos::Int
	heads::Int
	max_height::Int
	max_width::Int
	max_length::Int
	reduce_ratio::Float64
	name::String
end

Base.show(io::IO, model::SMTModel) =
	print(io, "SMTModel(", model.name, ": ", length(model.vocabulary), " tokens, ", length(model.layers), " decoder layers)")

"""
	load_smt(name::Symbol = :smt_fp_grandstaff) -> SMTModel
	load_smt(folder::AbstractString; reduce_ratio = 1.0) -> SMTModel

A model of the SMT family: by its name in [`SMT_MODELS`](@ref), downloaded the first time ([`download_smt`](@ref)), or
from a folder holding its `config.json` and `model.safetensors`, as the authors publish them.
"""
load_smt(name::Symbol = :smt_fp_grandstaff) = load_smt(download_smt(name); reduce_ratio = SMT_MODELS[name].reduce_ratio, name = String(name))

function load_smt(folder::AbstractString; reduce_ratio::Real = 1.0, name::AbstractString = basename(rstrip(folder, '/')))
	config = JSON.parsefile(joinpath(folder, "config.json"))
	_, tensors = read_safetensors(read(joinpath(folder, "model.safetensors")), joinpath(folder, "model.safetensors"))
	get(config, "in_channels", 1) == 1 || error("Hathor reads SMT models of one channel, grey images.")
	function tensor(key, dims...)
		haskey(tensors, key) || error("$(folder) has no tensor $(key).")
		t = tensors[key]
		prod(t.shape) == prod(dims) || error("The tensor $(key) of $(folder) has the shape $(t.shape), not $(reverse(collect(dims))).")
		reshape(copy(t.values), dims...)
	end
	# a linear layer of PyTorch, (out, in) row by row: read as (in, out), then turned
	linear(key, outputs, inputs) = (permutedims(tensor("$(key).weight", inputs, outputs)), tensor("$(key).bias", outputs))
	norm(key, n, epsilon) = SMTNorm(tensor("$(key).weight", n), tensor("$(key).bias", n), Float32(epsilon))
	channels = (64, 128, 256)
	depths = (3, 3, 9)
	# the stem: a 4 by 4 convolution of stride 4, (64, 1, 4, 4), read as (4 columns, 4 rows, 64)
	stem = permutedims(reshape(tensor("encoder.embeddings.patch_embeddings.weight", 4, 4, 1, 64), 16, 64))
	stem_bias = tensor("encoder.embeddings.patch_embeddings.bias", 64)
	stem_norm = norm("encoder.embeddings.layernorm", 64, 1e-6)
	stages = ConvNeXtStage[]
	for (s, c) in enumerate(channels)
		prefix = "encoder.encoder.stages.$(s - 1)"
		if s == 1
			downsample_norm, downsample, downsample_bias = nothing, nothing, nothing
		else
			previous = channels[s - 1]
			downsample_norm = norm("$(prefix).downsampling_layer.0", previous, 1e-6)
			# (out, in, 2, 2) read as (2 columns, 2 rows, in, out), then put in the order (in, column, row) of a patch
			w = tensor("$(prefix).downsampling_layer.1.weight", 2, 2, previous, c)
			downsample = permutedims(reshape(permutedims(w, (3, 1, 2, 4)), 4 * previous, c))
			downsample_bias = tensor("$(prefix).downsampling_layer.1.bias", c)
		end
		blocks = map(1:depths[s]) do b
			key = "$(prefix).layers.$(b - 1)"
			expand, expand_bias = linear("$(key).pwconv1", 4c, c)
			contract, contract_bias = linear("$(key).pwconv2", c, 4c)
			ConvNeXtBlock(reshape(tensor("$(key).dwconv.weight", 7, 7, 1, c), 7, 7, c), tensor("$(key).dwconv.bias", c),
				norm("$(key).layernorm", c, 1e-6), expand, expand_bias, contract, contract_bias, tensor("$(key).layer_scale_parameter", c))
		end
		push!(stages, ConvNeXtStage(downsample_norm, downsample, downsample_bias, blocks))
	end
	d = Int(config["d_model"])
	ff = Int(config["dim_ff"])
	vocabulary_size = Int(config["out_categories"])
	function attention(key)
		q, qb = linear("$(key).q_proj", d, d)
		k, kb = linear("$(key).k_proj", d, d)
		v, vb = linear("$(key).v_proj", d, d)
		o, ob = linear("$(key).out_proj", d, d)
		SMTAttention(q, qb, k, kb, v, vb, o, ob)
	end
	layers = map(1:Int(config["num_dec_layers"])) do l
		key = "decoder.decoder.layers.$(l - 1)"
		feed, feed_bias = linear("$(key).ffn.0", ff, d)
		back, back_bias = linear("$(key).ffn.3", d, ff)
		SMTDecoderLayer(attention("$(key).self_attn"), attention("$(key).cross_attn"),
			ntuple(i -> norm("$(key).norm_layers.$(i - 1)", d, 1e-5), 3), feed, feed_bias, back, back_bias)
	end
	embedding = tensor("decoder.embedding.weight", d, vocabulary_size)
	projection, projection_bias = linear("decoder.vocab_projection", vocabulary_size, d)
	vocabulary = Vector{String}(undef, vocabulary_size)
	for (id, token) in config["i2w"]
		vocabulary[parse(Int, id) + 1] = token
	end
	SMTModel(stem, stem_bias, stem_norm, stages, embedding, layers, projection, projection_bias, vocabulary,
		Int(config["w2i"]["<bos>"]), Int(config["w2i"]["<eos>"]), Int(config["num_attn_heads"]),
		Int(config["maxh"]), Int(config["maxw"]), Int(config["maxlen"]), Float64(reduce_ratio), String(name))
end

# ---------------------------------------------------------------------------------------------------------- the image

"""
	smt_image(model, image) -> Matrix{Float32}

An image as the model reads it, (width, height): turned grey as Pillow turns an RGB image grey (its alpha, if any,
dropped first, as `convert("RGB")` drops it), each value divided by 255, as the authors' `convert_img_to_tensor`
prepares it. `image` is a path or Seshat's (bands, width, height) bytes, as `read_image` gives them. A model whose
images were reduced in training (a `reduce_ratio` other than 1) is not yet read: their reduction is OpenCV's.
"""
smt_image(model::SMTModel, path::AbstractString) = smt_image(model, read_image(path))

function smt_image(model::SMTModel, image::AbstractArray{UInt8, 3})
	model.reduce_ratio == 1 || error("$(model.name) reads images reduced by $(model.reduce_ratio) with OpenCV's resize, which Hathor does not have yet.")
	bands, width, height = size(image)
	bands in (1, 3, 4) || error("An image of $(bands) bands; Hathor reads grey, RGB and RGBA images.")
	height <= model.max_height && width <= model.max_width ||
		error("An image of $(width) by $(height) pixels; $(model.name) reads images of at most $(model.max_width) by $(model.max_height).")
	Float32.(Seshat.grey(Array(image))) ./ 255f0
end

# -------------------------------------------------------------------------------------------------------- the encoder

"""Normalises each column of `x` (channels, ...) in place over its channels, as PyTorch's LayerNorm."""
function normalise!(x::AbstractMatrix{Float32}, norm::SMTNorm)
	c = size(x, 1)
	Threads.@threads for j in axes(x, 2)
		mean = 0f0
		@inbounds for i in 1:c
			mean += x[i, j]
		end
		mean /= c
		variance = 0f0
		@inbounds for i in 1:c
			variance += (x[i, j] - mean)^2
		end
		inverse = 1f0 / sqrt(variance / c + norm.epsilon)
		@inbounds for i in 1:c
			x[i, j] = (x[i, j] - mean) * inverse * norm.weight[i] + norm.bias[i]
		end
	end
	x
end

"""GELU, exact, as PyTorch's: x Φ(x)."""
gelu(x::Float32) = 0.5f0 * x * (1f0 + SpecialFunctions.erf(x / sqrt(2f0)))

"""The 7 by 7 convolution of each channel of `x` (channels, width, height), padded by 3 zeros, with its biases."""
function depthwise(x::Array{Float32, 3}, kernel::Array{Float32, 3}, bias::Vector{Float32})
	c, width, height = size(x)
	y = Array{Float32, 3}(undef, c, width, height)
	Threads.@threads for row in 1:height
		acc = Vector{Float32}(undef, c)
		@inbounds for col in 1:width
			copyto!(acc, bias)
			for ky in 1:7
				yy = row + ky - 4
				1 <= yy <= height || continue
				for kx in 1:7
					xx = col + kx - 4
					1 <= xx <= width || continue
					@simd for i in 1:c
						acc[i] += kernel[kx, ky, i] * x[i, xx, yy]
					end
				end
			end
			for i in 1:c
				y[i, col, row] = acc[i]
			end
		end
	end
	y
end

"""A block of the ConvNeXt on `x` (channels, width, height), in place: x + scale (linear (GELU (linear (norm (convolution x)))))."""
function block!(x::Array{Float32, 3}, block::ConvNeXtBlock; chunk::Int = 4096)
	c = size(x, 1)
	y = reshape(depthwise(x, block.depthwise, block.depthwise_bias), c, :)
	normalise!(y, block.norm)
	flat = reshape(x, c, :)
	n = size(flat, 2)
	hidden = Matrix{Float32}(undef, 4c, chunk)
	out = Matrix{Float32}(undef, c, chunk)
	# the two linear layers a chunk of pixels at a time, so that the 4c channels between them are never all held
	for first in 1:chunk:n
		last = min(first + chunk - 1, n)
		m = last - first + 1
		h = view(hidden, :, 1:m)
		o = view(out, :, 1:m)
		LinearAlgebra.mul!(h, block.expand, view(y, :, first:last))
		h .= gelu.(h .+ block.expand_bias)
		LinearAlgebra.mul!(o, block.contract, h)
		view(flat, :, first:last) .+= block.scale .* (o .+ block.contract_bias)
	end
	x
end

"""
A convolution of kernel and stride `k` on `x` (channels, width, height), its weights (out, channels k k) in the order
(channel, column, row) of a patch: the matrix product of the weights and the patches.
"""
function patches(x::Array{Float32, 3}, weights::Matrix{Float32}, bias::Vector{Float32}, k::Int)
	c, width, height = size(x)
	w, h = width ÷ k, height ÷ k
	columns = Matrix{Float32}(undef, c * k * k, w * h)
	Threads.@threads for row in 1:h
		@inbounds for col in 1:w
			j = col + (row - 1) * w
			i = 0
			for ky in 1:k, kx in 1:k
				for ch in 1:c
					columns[i += 1, j] = x[ch, (col - 1) * k + kx, (row - 1) * k + ky]
				end
			end
		end
	end
	out = weights * columns
	out .+= bias
	reshape(out, size(weights, 1), w, h)
end

"""The ConvNeXt's features of a prepared image (width, height): (256, width ÷ 16, height ÷ 16)."""
function smt_encode(model::SMTModel, image::Matrix{Float32})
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
	x
end

# -------------------------------------------------------------------------------------------------------- the decoder

"""
The 2D positional encoding of a grid of `width` by `height` (d, width height), the grid's positions column first, as
the authors' `PositionalEncoding2D`: the first half of the channels by the row, sines and cosines in turn, the second
half by the column.
"""
function positions_2d(d::Int, width::Int, height::Int)
	pe = Matrix{Float32}(undef, d, width * height)
	log10000 = log(1f4)
	for row in 1:height, col in 1:width
		j = col + (row - 1) * width
		for i in 0:(d ÷ 4 - 1)
			frequency = exp(-Float32(2i) / d * log10000)
			h = Float32(row - 1) * frequency
			w = Float32(col - 1) * frequency
			pe[2i + 1, j] = sin(h)
			pe[2i + 2, j] = cos(h)
			pe[d ÷ 2 + 2i + 1, j] = sin(w)
			pe[d ÷ 2 + 2i + 2, j] = cos(w)
		end
	end
	pe
end

"""The 1D positional encoding of the token at `position` (counted from 0), as the authors' `PositionalEncoding1D`."""
function position_1d(d::Int, position::Int)
	pe = Vector{Float32}(undef, d)
	log10000 = log(1f4)
	for i in 0:(d ÷ 2 - 1)
		angle = Float32(position) * exp(-Float32(2i) / d * log10000)
		pe[2i + 1] = sin(angle)
		pe[2i + 2] = cos(angle)
	end
	pe
end

"""The softmax of `x`, in place."""
function softmax!(x::AbstractVector{Float32})
	m = maximum(x)
	x .= exp.(x .- m)
	x ./= sum(x)
end

"""
The decoder's state for one image: the image's features with and without their positional encoding (d, positions),
and the keys and values of the tokens written so far, layer by layer.
"""
struct SMTState
	memory_keys::Matrix{Float32}
	memory_values::Matrix{Float32}
	keys::Vector{Matrix{Float32}}
	values::Vector{Matrix{Float32}}
end

function SMTState(model::SMTModel, features::Array{Float32, 3})
	d, width, height = size(features)
	memory = reshape(features, d, :)
	n = length(model.layers)
	SMTState(memory .+ positions_2d(d, width, height), copy(memory),
		[Matrix{Float32}(undef, d, model.max_length) for _ in 1:n], [Matrix{Float32}(undef, d, model.max_length) for _ in 1:n])
end

"""
Attention to the image of one query: the keys of the image are its features with their positional encoding, its
values the features without, both projected. The projections are applied to the query and to the weighted sum instead
of to every position, which gives the same products: qᵀ(K m + b) = (Kᵀq)ᵀ m + qᵀb, and Σ p (V m + b) = V (Σ p m) + b.
"""
function cross_attention(a::SMTAttention, x::Vector{Float32}, state::SMTState, heads::Int)
	d = length(x)
	dh = d ÷ heads
	scale = Float32(dh)^-0.5f0
	q = a.query * x .+ a.query_bias
	# each head's query turned back through the key projection: (d, heads)
	r = Matrix{Float32}(undef, d, heads)
	offsets = Vector{Float32}(undef, heads)
	for h in 1:heads
		rows = (h - 1) * dh + 1:h * dh
		r[:, h] = transpose(view(a.key, rows, :)) * view(q, rows)
		offsets[h] = sum(view(q, rows) .* view(a.key_bias, rows))
	end
	scores = transpose(state.memory_keys) * r
	for h in 1:heads
		s = view(scores, :, h)
		s .= (s .+ offsets[h]) .* scale
		softmax!(s)
	end
	z = state.memory_values * scores
	out = Vector{Float32}(undef, d)
	for h in 1:heads
		rows = (h - 1) * dh + 1:h * dh
		out[rows] = view(a.value, rows, :) * view(z, :, h) .+ view(a.value_bias, rows)
	end
	a.output * out .+ a.output_bias
end

"""Attention of the token at `t` (counted from 1) to itself and the tokens before it, its key and value kept for those after."""
function self_attention(a::SMTAttention, x::Vector{Float32}, keys::Matrix{Float32}, values::Matrix{Float32}, t::Int, heads::Int)
	d = length(x)
	dh = d ÷ heads
	scale = Float32(dh)^-0.5f0
	q = a.query * x .+ a.query_bias
	keys[:, t] = a.key * x .+ a.key_bias
	values[:, t] = a.value * x .+ a.value_bias
	out = Vector{Float32}(undef, d)
	for h in 1:heads
		rows = (h - 1) * dh + 1:h * dh
		s = transpose(view(keys, rows, 1:t)) * view(q, rows) .* scale
		softmax!(s)
		out[rows] = view(values, rows, 1:t) * s
	end
	a.output * out .+ a.output_bias
end

"""Normalises a vector in place, as PyTorch's LayerNorm."""
normalise!(x::Vector{Float32}, norm::SMTNorm) = (normalise!(reshape(x, :, 1), norm); x)

"""The scores of the next token (one for each of the vocabulary) after the token `id` at the position `t` (from 1)."""
function smt_step!(state::SMTState, model::SMTModel, id::Int, t::Int)
	d = size(model.embedding, 1)
	x = model.embedding[:, id + 1] .+ position_1d(d, t - 1)
	for (l, layer) in enumerate(model.layers)
		x = x .+ self_attention(layer.self_attention, x, state.keys[l], state.values[l], t, model.heads)
		normalise!(x, layer.norms[1])
		x = x .+ cross_attention(layer.cross_attention, x, state, model.heads)
		normalise!(x, layer.norms[2])
		hidden = max.(layer.feed * x .+ layer.feed_bias, 0f0)
		x = x .+ (layer.back * hidden .+ layer.back_bias)
		normalise!(x, layer.norms[3])
	end
	model.projection * x .+ model.projection_bias
end

"""
	read_score(model, image; max_length = model.max_length) -> (tokens, text)

The score in `image` (a path, or Seshat's bytes of an image) as `model` reads it, token by token, each the most likely
after those before it (greedy decoding, as the authors' `predict`), until `<eos>` or `max_length` tokens. `text` is
the tokens joined as the authors print them: `<b>` a new line, `<s>` a space, `<t>` a tab; for SMT++ trained on
FP-GrandStaff it is the score in `**kern`.
"""
function read_score(model::SMTModel, image; max_length::Integer = model.max_length)
	state = SMTState(model, smt_encode(model, smt_image(model, image)))
	tokens = String[]
	id = model.bos
	for t in 1:min(max_length, model.max_length) - 1
		id = argmax(smt_step!(state, model, id, t)) - 1
		id == model.eos && break
		push!(tokens, model.vocabulary[id + 1])
	end
	tokens, replace(join(tokens), "<b>" => "\n", "<s>" => " ", "<t>" => "\t")
end

"""
	smt_scores(model, image, ids) -> Matrix{Float32}

The scores of the vocabulary (vocabulary, length(ids)) after each token of `ids` (ids of the vocabulary, from `<bos>`),
each given the tokens of `ids` before it: what the authors' `forward` gives for a decoder input `ids`. For checks
against their code.
"""
function smt_scores(model::SMTModel, image, ids::AbstractVector{<:Integer})
	state = SMTState(model, smt_encode(model, smt_image(model, image)))
	reduce(hcat, [smt_step!(state, model, id, t) for (t, id) in enumerate(ids)])
end
