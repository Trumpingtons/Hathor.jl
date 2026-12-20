# License: AGPL-3.0.
#
# Hathor's port of Transcoda (Dratschuk and Swoboda, 2026), which reads a whole page of printed music into **kern,
# from the code its authors publish with its weights (huggingface.co/btrkeks/transcoda-59M-zeroshot-v1, at the commit
# b529f8a: modeling_transcoda.py, frontends.py, vision_frontend.py, encoder.py and configuration_transcoda.py, and the
# preparation of a page its model card gives), Copyright the Transcoda authors, licensed under the GNU Affero General
# Public License, version 3 only (github.com/btrkeks/Transcoda). The files of src/transcoda are this port and keep that
# licence; the rest of Hathor is MIT and only calls them. Its encoder is the ConvNeXt V2 of Hugging Face's Transformers
# 4.57.3 (models/convnextv2/modeling_convnextv2.py), its positions in the decoder the rotary embeddings of torchtune
# (RotaryPositionalEmbeddings), and its reading the greedy and beam searches of Transformers' `generate`, with their
# repetition penalty (generation/utils.py and logits_process.py), as the authors' code calls them.
#
# Transcoda model weights by Daniel Dratschuk and Paul Swoboda, https://huggingface.co/btrkeks/transcoda-59M-zeroshot-v1,
# licensed under CC BY 4.0.
#
# A page, scaled to 1050 pixels wide and cut or padded to 1485 high, goes through a ConvNeXt V2 (four stages of 96, 192,
# 384 and 768 channels, of 3, 3, 9 and 3 blocks, each block's hidden channels normalised over the whole page, the global
# response normalisation), which turns it into 768 numbers for each square of 32 by 32 pixels; a network of two layers
# makes them 512, the decoder's width. A Transformer decoder of 8 layers, each normalised before its attention as its
# input comes in, then writes the page's tokens one by one, each from the tokens before it, whose positions it turns
# by rotary embeddings, and from the grid, whose keys carry its 2D positional encoding and whose values do not. Its
# 3,000 tokens are pieces of **kern text, from a single character to a whole note with its beam.
#
# Layouts as in smt.jl: an image is (bands, width, height); the encoder's features (channels, width, height); the
# decoder's (512, positions). A tensor of PyTorch, (rows, ..., columns) row by row, is read as the same values in the
# reverse order of its dimensions.

"""
A model of Transcoda: where its files come from, pinned to a commit, each with its SHA-256.
"""
struct TranscodaSource
	repository::String
	commit::String
	files::Vector{Pair{String, String}}
end

"""
The models of Transcoda Hathor reads, by name. `:transcoda_59m_zeroshot_v1`, Transcoda trained on 310,554 pages
engraved by Verovio and on no real scans, at the commit b529f8a of `huggingface.co/btrkeks/transcoda-59M-zeroshot-v1`,
CC BY 4.0.
"""
const TRANSCODA_MODELS = Dict(
	:transcoda_59m_zeroshot_v1 => TranscodaSource("btrkeks/transcoda-59M-zeroshot-v1", "b529f8aa5d996d9224df3395b5b92d0867343c91",
		["config.json" => "cfc0e10ac91ce41ead4ab9c6d843c142ce267275dbef6856e467f417f5542db6",
		 "model.safetensors" => "c173a3b75b8a7558fa8670e9161b995c14ae879a5ea5ede91759dd9f403ee52a"]),
)

"""
	download_transcoda(name = :transcoda_59m_zeroshot_v1; folder = joinpath(models_folder(), ...)) -> folder

The files of the model `name` of [`TRANSCODA_MODELS`](@ref), downloaded from Hugging Face at their commit into `folder`
unless they are there already, each checked by its SHA-256.
"""
function download_transcoda(name::Symbol = :transcoda_59m_zeroshot_v1; folder::AbstractString = joinpath(models_folder(), replace(String(name), '_' => '-')))
	haskey(TRANSCODA_MODELS, name) || throw(ArgumentError("Hathor has no Transcoda model named $(name); it has $(join(sort!(collect(keys(TRANSCODA_MODELS))), ", "))."))
	source = TRANSCODA_MODELS[name]
	download_pinned(source.repository, source.commit, source.files, folder)
end

"""A block of the ConvNeXt V2: a 7 by 7 convolution of each channel, a normalisation, two linear layers with GELU and the global response normalisation between."""
struct ConvNeXtV2Block
	depthwise::Array{Float32, 3}   # (7, 7, channels): a kernel for each channel
	depthwise_bias::Vector{Float32}
	norm::SMTNorm
	expand::Matrix{Float32}        # (4 channels, channels)
	expand_bias::Vector{Float32}
	grn_weight::Vector{Float32}    # 4 channels
	grn_bias::Vector{Float32}
	contract::Matrix{Float32}      # (channels, 4 channels)
	contract_bias::Vector{Float32}
end

"""A stage of the ConvNeXt V2: its downsampling (a normalisation, then a 2 by 2 convolution of stride 2), if it has one, then its blocks."""
struct ConvNeXtV2Stage
	downsample_norm::Union{Nothing, SMTNorm}
	downsample::Union{Nothing, Matrix{Float32}}  # (out channels, 4 in channels), by (channel, column, row) of the 2 by 2 patch
	downsample_bias::Union{Nothing, Vector{Float32}}
	blocks::Vector{ConvNeXtV2Block}
end

"""
A layer of Transcoda's decoder: attention to the tokens before, its queries, keys and values in one projection
(3 d, d), attention to the page, and a feed-forward network, each with a normalisation of its input.
"""
struct TranscodaLayer
	qkv::Matrix{Float32}
	qkv_bias::Vector{Float32}
	self_output::Matrix{Float32}
	self_output_bias::Vector{Float32}
	cross_attention::SMTAttention
	norms::NTuple{3, SMTNorm}
	feed::Matrix{Float32}
	feed_bias::Vector{Float32}
	back::Matrix{Float32}
	back_bias::Vector{Float32}
end

"""
Transcoda, read by [`load_transcoda`](@ref): the ConvNeXt V2 that encodes a page, the network that brings its features
to the decoder's width, and the decoder that writes its tokens, with its vocabulary (`vocabulary[id + 1]` is the token
`id`). A page is read at `width` by `height` pixels; `frequencies` are the angles by which the rotary embeddings turn
each pair of a head's numbers, for each position.
"""
struct TranscodaModel
	stem::Matrix{Float32}          # (96, 48): the 4 by 4 patches of the three bands, by band, column then row
	stem_bias::Vector{Float32}
	stem_norm::SMTNorm
	stages::Vector{ConvNeXtV2Stage}
	project_in::Matrix{Float32}    # (2048, 768)
	project_in_bias::Vector{Float32}
	project_out::Matrix{Float32}   # (512, 2048)
	project_out_bias::Vector{Float32}
	embedding::Matrix{Float32}     # (512, vocabulary)
	layers::Vector{TranscodaLayer}
	final_norm::SMTNorm
	projection::Matrix{Float32}    # (vocabulary, 512)
	projection_bias::Vector{Float32}
	vocabulary::Vector{String}
	bos::Int
	eos::Int
	heads::Int
	frequencies::Vector{Float32}
	width::Int
	height::Int
	name::String
end

Base.show(io::IO, model::TranscodaModel) =
	print(io, "TranscodaModel(", model.name, ": ", length(model.vocabulary), " tokens, ", length(model.layers), " decoder layers)")

"""
	load_transcoda(name::Symbol = :transcoda_59m_zeroshot_v1) -> TranscodaModel
	load_transcoda(folder::AbstractString) -> TranscodaModel

Transcoda: by its name in [`TRANSCODA_MODELS`](@ref), downloaded the first time ([`download_transcoda`](@ref)), or from
a folder holding its `config.json` and `model.safetensors`, as its authors publish them.
"""
load_transcoda(name::Symbol = :transcoda_59m_zeroshot_v1) = load_transcoda(download_transcoda(name); name = String(name))

function load_transcoda(folder::AbstractString; name::AbstractString = basename(rstrip(folder, '/')))
	config = JSON.parsefile(joinpath(folder, "config.json"))
	get(config, "vision_frontend", "conv") == "conv" && get(config, "positional_encoding", "rope") == "rope" &&
		get(config, "encoder_model_name_or_path", "") == "facebook/convnextv2-tiny-22k-224" ||
		error("Hathor reads Transcoda models of a ConvNeXt V2 Tiny and rotary positions; $(folder) is another.")
	_, tensors = read_safetensors(read(joinpath(folder, "model.safetensors")), joinpath(folder, "model.safetensors"))
	function tensor(key, dims...)
		haskey(tensors, key) || error("$(folder) has no tensor $(key).")
		t = tensors[key]
		prod(t.shape) == prod(dims) || error("The tensor $(key) of $(folder) has the shape $(t.shape), not $(reverse(collect(dims))).")
		reshape(copy(t.values), dims...)
	end
	# a linear layer of PyTorch, (out, in) row by row: read as (in, out), then turned
	linear(key, outputs, inputs) = (permutedims(tensor("$(key).weight", inputs, outputs)), tensor("$(key).bias", outputs))
	norm(key, n, epsilon) = SMTNorm(tensor("$(key).weight", n), tensor("$(key).bias", n), Float32(epsilon))
	# a convolution of kernel and stride k, (out, in, k, k): read as (k columns, k rows, in, out), then put in the order
	# (in, column, row) of a patch
	strided(key, inputs, outputs, k) =
		permutedims(reshape(permutedims(tensor(key, k, k, inputs, outputs), (3, 1, 2, 4)), k * k * inputs, outputs))
	encoder = "frontend.encoder"
	channels = (96, 192, 384, 768)
	depths = (3, 3, 9, 3)
	stem = strided("$(encoder).embeddings.patch_embeddings.weight", 3, channels[1], 4)
	stem_bias = tensor("$(encoder).embeddings.patch_embeddings.bias", channels[1])
	stem_norm = norm("$(encoder).embeddings.layernorm", channels[1], 1e-6)
	stages = ConvNeXtV2Stage[]
	for (s, c) in enumerate(channels)
		prefix = "$(encoder).encoder.stages.$(s - 1)"
		if s == 1
			downsample_norm, downsample, downsample_bias = nothing, nothing, nothing
		else
			previous = channels[s - 1]
			downsample_norm = norm("$(prefix).downsampling_layer.0", previous, 1e-6)
			downsample = strided("$(prefix).downsampling_layer.1.weight", previous, c, 2)
			downsample_bias = tensor("$(prefix).downsampling_layer.1.bias", c)
		end
		blocks = map(1:depths[s]) do b
			key = "$(prefix).layers.$(b - 1)"
			expand, expand_bias = linear("$(key).pwconv1", 4c, c)
			contract, contract_bias = linear("$(key).pwconv2", c, 4c)
			ConvNeXtV2Block(reshape(tensor("$(key).dwconv.weight", 7, 7, 1, c), 7, 7, c), tensor("$(key).dwconv.bias", c),
				norm("$(key).layernorm", c, 1e-6), expand, expand_bias, tensor("$(key).grn.weight", 4c), tensor("$(key).grn.bias", 4c),
				contract, contract_bias)
		end
		push!(stages, ConvNeXtV2Stage(downsample_norm, downsample, downsample_bias, blocks))
	end
	d = Int(config["d_model"])
	ff = Int(config["dim_ff"])
	heads = Int(config["num_attn_heads"])
	hidden = max(d, round(Int, d * Float64(config["projector_hidden_mult"])))
	project_in, project_in_bias = linear("frontend.projector.fc1", hidden, channels[end])
	project_out, project_out_bias = linear("frontend.projector.fc2", d, hidden)
	vocabulary_size = Int(config["out_categories"])
	layers = map(1:Int(config["num_hidden_layers"])) do l
		key = "decoder.decoder.layers.$(l - 1)"
		qkv, qkv_bias = linear("$(key).self_attn.qkv_proj", 3d, d)
		self_output, self_output_bias = linear("$(key).self_attn.out_proj", d, d)
		q, qb = linear("$(key).cross_attn.q_proj", d, d)
		k, kb = linear("$(key).cross_attn.k_proj", d, d)
		v, vb = linear("$(key).cross_attn.v_proj", d, d)
		o, ob = linear("$(key).cross_attn.out_proj", d, d)
		feed, feed_bias = linear("$(key).ffn.0", ff, d)
		back, back_bias = linear("$(key).ffn.3", d, ff)
		TranscodaLayer(qkv, qkv_bias, self_output, self_output_bias, SMTAttention(q, qb, k, kb, v, vb, o, ob),
			ntuple(i -> norm("$(key).norm_layers.$(i - 1)", d, 1e-5), 3), feed, feed_bias, back, back_bias)
	end
	projection, projection_bias = linear("decoder.vocab_projection", vocabulary_size, d)
	vocabulary = Vector{String}(undef, vocabulary_size)
	for (id, token) in config["i2w"]
		vocabulary[parse(Int, id) + 1] = token
	end
	# torchtune's angles: 1 / θ^(2i / the size of a head), for each pair i of a head's numbers
	head = d ÷ heads
	theta = Float32(config["rope_theta"])
	frequencies = [1f0 / theta^(Float32(2i) / head) for i in 0:(head ÷ 2 - 1)]
	TranscodaModel(stem, stem_bias, stem_norm, stages, project_in, project_in_bias, project_out, project_out_bias,
		tensor("decoder.embedding.weight", d, vocabulary_size), layers, norm("decoder.decoder.final_norm", d, 1e-5),
		projection, projection_bias, vocabulary, Int(config["bos_token_id"]), Int(config["eos_token_id"]), heads,
		frequencies, 1050, 1485, String(name))
end

# ---------------------------------------------------------------------------------------------------------- the page

"""
	transcoda_image(model, image) -> Array{Float32, 3}

A page as Transcoda reads it, (3, width, height): in colour, as Pillow's `convert("RGB")` makes it (a grey image's
band three times, an alpha dropped); scaled to the model's width (1050 pixels), its height in proportion, rounded
down, by Pillow's bilinear filter, band by band; its rows beyond the model's height (1485) cut off, or white rows added
below it up to that height; each value v then made (v / 255 - 0.5) / 0.5, from -1 to 1, as the model card prepares a
page. `image` is a path or Seshat's (bands, width, height) bytes, as `read_image` gives them.
"""
transcoda_image(model::TranscodaModel, path::AbstractString) = transcoda_image(model, read_image(path))

function transcoda_image(model::TranscodaModel, image::AbstractArray{UInt8, 3})
	bands, width, height = size(image)
	bands in (1, 3, 4) || error("An image of $(bands) bands; Hathor reads grey, RGB and RGBA images.")
	scaled_height = max(1, trunc(Int, height * (model.width / width)))
	page = fill(1f0, 3, model.width, model.height)
	for band in 1:3
		scaled = Seshat.resize(Matrix(view(image, bands == 1 ? 1 : band, :, :)), model.width, scaled_height; filter = :bilinear)
		rows = min(scaled_height, model.height)
		@views page[band, :, 1:rows] .= (Float32.(scaled[:, 1:rows]) ./ 255f0 .- 0.5f0) ./ 0.5f0
	end
	page
end

# -------------------------------------------------------------------------------------------------------- the encoder

"""
A block of the ConvNeXt V2 on `x` (channels, width, height), in place: x + linear (GRN (GELU (linear (norm (convolution
x))))), where the global response normalisation multiplies each hidden channel by one plus its weight times its norm
over the page divided by the mean of the channels' norms, and adds its bias.
"""
function block!(x::Array{Float32, 3}, block::ConvNeXtV2Block)
	c = size(x, 1)
	y = reshape(depthwise(x, block.depthwise, block.depthwise_bias), c, :)
	normalise!(y, block.norm)
	hidden = block.expand * y
	Threads.@threads for j in axes(hidden, 2)
		@inbounds for i in axes(hidden, 1)
			hidden[i, j] = gelu(hidden[i, j] + block.expand_bias[i])
		end
	end
	norms = sqrt.(vec(sum(abs2, hidden; dims = 2)))
	scale = 1f0 .+ block.grn_weight .* (norms ./ (mean(norms) + 1f-6))
	hidden .= hidden .* scale .+ block.grn_bias
	LinearAlgebra.mul!(y, block.contract, hidden)
	reshape(x, c, :) .+= y .+ block.contract_bias
	x
end

"""
The decoder's memory of a prepared page (3, width, height): the ConvNeXt V2's features, (768, width ÷ 32, height ÷ 32),
brought to the decoder's width by the network of two layers with GELU between, with and without their 2D positional
encoding: the keys and values of the attention to the page.
"""
function transcoda_encode(model::TranscodaModel, image::Array{Float32, 3})
	x = patches(image, model.stem, model.stem_bias, 4)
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
	_, width, height = size(x)
	hidden = gelu.(model.project_in * reshape(x, size(x, 1), :) .+ model.project_in_bias)
	memory = model.project_out * hidden .+ model.project_out_bias
	SMTState(memory .+ positions_2d(size(memory, 1), width, height), memory, Matrix{Float32}[], Matrix{Float32}[])
end

# -------------------------------------------------------------------------------------------------------- the decoder

"""
The keys and values of the tokens written, layer by layer, a column for each token of each reading (each beam), which
a reading names in its `history`; grown as tokens are written.
"""
mutable struct TranscodaCache
	keys::Vector{Matrix{Float32}}
	values::Vector{Matrix{Float32}}
	used::Int
end

TranscodaCache(model::TranscodaModel, capacity::Int) =
	TranscodaCache([Matrix{Float32}(undef, size(model.embedding, 1), capacity) for _ in model.layers],
		[Matrix{Float32}(undef, size(model.embedding, 1), capacity) for _ in model.layers], 0)

"""A new column of the cache, its matrices made twice as wide when they are full."""
function new_column!(cache::TranscodaCache)
	if cache.used == size(cache.keys[1], 2)
		for l in eachindex(cache.keys)
			cache.keys[l] = hcat(cache.keys[l], similar(cache.keys[l]))
			cache.values[l] = hcat(cache.values[l], similar(cache.values[l]))
		end
	end
	cache.used += 1
end

"""
Turns each pair of numbers (2i + 1, 2i + 2) of each head of `x` by the angle `position` × `frequencies[i + 1]`, as
torchtune's rotary embeddings turn the queries and keys of the token at `position` (counted from 0).
"""
function rotate!(x::Vector{Float32}, position::Int, heads::Int, frequencies::Vector{Float32})
	head = length(x) ÷ heads
	for (i, frequency) in enumerate(frequencies)
		angle = Float32(position) * frequency
		c, s = cos(angle), sin(angle)
		@inbounds for h in 0:heads - 1
			a = h * head + 2i - 1
			x0, x1 = x[a], x[a + 1]
			x[a] = x0 * c - x1 * s
			x[a + 1] = x1 * c + x0 * s
		end
	end
	x
end

"""
Attention of the token at `position` (counted from 0) to itself and the tokens of `history` before it, its query and
key turned by their rotary embeddings, its key and value kept in the cache's `column`; scaled by the square root of the
size of a head.
"""
function self_attention(layer::TranscodaLayer, x::Vector{Float32}, keys::Matrix{Float32}, values::Matrix{Float32},
		history::Vector{Int}, column::Int, position::Int, model::TranscodaModel)
	d = length(x)
	heads = model.heads
	head = d ÷ heads
	qkv = layer.qkv * x .+ layer.qkv_bias
	q = rotate!(qkv[1:d], position, heads, model.frequencies)
	keys[:, column] = rotate!(qkv[d + 1:2d], position, heads, model.frequencies)
	values[:, column] = view(qkv, 2d + 1:3d)
	scale = Float32(head)^-0.5f0
	scores = Matrix{Float32}(undef, length(history), heads)
	@inbounds for (i, j) in enumerate(history), h in 1:heads
		s = 0f0
		@simd for r in (h - 1) * head + 1:h * head
			s += keys[r, j] * q[r]
		end
		scores[i, h] = s * scale
	end
	out = zeros(Float32, d)
	for h in 1:heads
		p = softmax!(view(scores, :, h))
		@inbounds for (i, j) in enumerate(history)
			w = p[i]
			@simd for r in (h - 1) * head + 1:h * head
				out[r] += w * values[r, j]
			end
		end
	end
	layer.self_output * out .+ layer.self_output_bias
end

"""
The scores of the next token (one for each of the vocabulary) after the token `id`, the next of a reading whose
tokens before it are kept in the cache's columns `history`, to which the new token's column is added.
"""
function transcoda_step!(cache::TranscodaCache, memory::SMTState, model::TranscodaModel, history::Vector{Int}, id::Int)
	position = length(history)
	column = new_column!(cache)
	push!(history, column)
	x = model.embedding[:, id + 1]
	for (l, layer) in enumerate(model.layers)
		x .+= self_attention(layer, normalise!(copy(x), layer.norms[1]), cache.keys[l], cache.values[l], history, column, position, model)
		x .+= cross_attention(layer.cross_attention, normalise!(copy(x), layer.norms[2]), memory, model.heads, true)
		hidden = gelu.(layer.feed * normalise!(copy(x), layer.norms[3]) .+ layer.feed_bias)
		x .+= layer.back * hidden .+ layer.back_bias
	end
	normalise!(x, model.final_norm)
	model.projection * x .+ model.projection_bias
end

"""
The repetition penalty of Transformers' `RepetitionPenaltyLogitsProcessor` on `scores`, in place: the score of each
token of `ids` divided by `penalty` if it is positive, multiplied by it if it is negative.
"""
function penalise!(scores::Vector{Float32}, ids::Vector{Int}, penalty::Float32)
	for id in unique(ids)
		s = scores[id + 1]
		scores[id + 1] = s < 0 ? s * penalty : s / penalty
	end
	scores
end

"""The logarithm of the softmax of `x`."""
function log_softmax(x::Vector{Float32})
	m = maximum(x)
	x .- (m + log(sum(exp.(x .- m))))
end

"""
The ids of a reading from `<bos>`, each the most likely after those before it, their scores after the repetition
penalty, until `<eos>` or `max_length` ids, `<bos>` counted: Transformers' greedy search.
"""
function transcoda_greedy(model::TranscodaModel, memory::SMTState, max_length::Int, penalty::Float32)
	cache = TranscodaCache(model, min(max_length, 512))
	ids = [model.bos]
	history = Int[]
	while length(ids) < max_length
		scores = penalise!(transcoda_step!(cache, memory, model, history, ids[end]), ids, penalty)
		push!(ids, argmax(scores) - 1)
		ids[end] == model.eos && break
	end
	ids
end

"""
The ids of a reading from `<bos>` found by Transformers' beam search of `beams` beams, as its `_beam_search` runs with
`early_stopping` and the `length_penalty` given: at each step the 2 × `beams` best continuations of the beams, by the
sum of their tokens' log-probabilities after the repetition penalty; those that end (in `<eos>`, or at `max_length` ids)
among the first `beams` kept as finished readings, their scores divided by their length raised to the length penalty,
and the best `beams` of the others continued; until `beams` readings have finished, or no beam can do better than the
worst of them, or every continuation ends. The best finished reading.
"""
function transcoda_beam(model::TranscodaModel, memory::SMTState, beams::Int, max_length::Int, penalty::Float32, length_penalty::Float32)
	vocabulary = length(model.vocabulary)
	keep = 2beams
	cache = TranscodaCache(model, beams * min(max_length, 512))
	running = [[model.bos] for _ in 1:beams]
	histories = [Int[] for _ in 1:beams]
	running_scores = fill(-1f9, beams)
	running_scores[1] = 0f0
	finished = [Int[] for _ in 1:beams]
	finished_scores = fill(-1f9, beams)
	finished_flags = falses(beams)
	improvable = true
	len = 1
	while true
		scores = Vector{Float32}(undef, beams * vocabulary)
		for b in 1:beams
			span = (b - 1) * vocabulary + 1:b * vocabulary
			if len == 1 && b > 1
				# the beams but the first start at -1e9: none of their continuations is among the best
				scores[span] .= -Inf32
				continue
			end
			log_probabilities = penalise!(log_softmax(transcoda_step!(cache, memory, model, histories[b], running[b][end])), running[b], penalty)
			scores[span] .= log_probabilities .+ running_scores[b]
		end
		top = partialsortperm(scores, 1:keep; rev = true)
		top_scores = scores[top]
		sources = (top .- 1) .÷ vocabulary .+ 1
		tokens = (top .- 1) .% vocabulary
		ends = (tokens .== model.eos) .| (len + 1 >= max_length)
		candidates = [vcat(running[sources[k]], tokens[k]) for k in 1:keep]
		# the readings that end, among the first `beams`, against those finished before
		just_finished = ends .& ((1:keep) .<= beams)
		ended_scores = top_scores ./ Float32(len)^length_penalty
		ended_scores .+= (all(finished_flags) ? -1f9 : 0f0) + (improvable ? 0f0 : -1f9)
		ended_scores .+= ifelse.(just_finished, 0f0, -1f9)
		merged_scores = vcat(finished_scores, ended_scores)
		merged = vcat(finished, candidates)
		merged_flags = vcat(finished_flags, just_finished)
		best = partialsortperm(merged_scores, 1:beams; rev = true)
		finished, finished_scores, finished_flags = merged[best], merged_scores[best], merged_flags[best]
		# the beams that go on
		continuing_scores = top_scores .+ ifelse.(ends, -1f9, 0f0)
		next = partialsortperm(continuing_scores, 1:beams; rev = true)
		running = candidates[next]
		histories = [copy(histories[sources[k]]) for k in next]
		running_scores = continuing_scores[next]
		len += 1
		worst = all(finished_flags) ? minimum(finished_scores) : -1f9
		improvable = improvable && running_scores[1] / Float32(len - 1)^length_penalty > worst
		improvable && !all(finished_flags) && !all(ends) || break
	end
	finished[1]
end

"""
	read_score(model::TranscodaModel, image; beams = 1, max_length = 2048, repetition_penalty = 1.1, length_penalty = 1.0) -> (tokens, text)

The page of printed music in `image` (a path, or Seshat's bytes of an image) as Transcoda reads it, in **kern, without
its first line of `**kern`s and its last of `*-`s: prepared by [`transcoda_image`](@ref), then read token by token
with the repetition penalty of its authors, until `<eos>` or `max_length` tokens, `<bos>` counted. `beams = 1`, the
default of the model's `generation_config.json`, takes the most likely token each time (greedy decoding); `beams = 3`
searches with three beams, as the authors read the pages of their published results. `text` is the tokens joined.
"""
function read_score(model::TranscodaModel, image; beams::Integer = 1, max_length::Integer = 2048,
		repetition_penalty::Real = 1.1, length_penalty::Real = 1.0)
	memory = transcoda_encode(model, transcoda_image(model, image))
	ids = beams == 1 ? transcoda_greedy(model, memory, Int(max_length), Float32(repetition_penalty)) :
		transcoda_beam(model, memory, Int(beams), Int(max_length), Float32(repetition_penalty), Float32(length_penalty))
	tokens = String[]
	for id in ids[2:end]
		id == model.eos && break
		push!(tokens, model.vocabulary[id + 1])
	end
	tokens, join(tokens)
end
