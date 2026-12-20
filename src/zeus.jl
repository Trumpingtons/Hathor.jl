# Zeus (Mayer, Straka, Hajič and Pecina, 2024), which reads a system of pianoform music into the Linearized MusicXML
# (LMX) of its authors, ported from their code (github.com/ufal/olimpic-icdar24, at the commit f4f45ac: zeus/zeus.py),
# Copyright the Institute of Formal and Applied Linguistics, Charles University, MIT License. Its weights are the 2024
# models of the authors' releases, under CC BY-SA 4.0, their Keras files converted to safetensors, each tensor under its
# name and with its values unchanged, and published with the authors' other files in Hathor's release models-1.

"""Where a Zeus model is published: its archive in Hathor's release models-1 and the archive's SHA-256."""
struct ZeusSource
	archive::String
	sha256::String
end

"""
The Zeus models Hathor reads, each by its name: `:zeus_olimpic`, trained on the synthetic systems of OLiMPiC 1.0
(zeus-olimpic-1.0-2024-02-12); `:zeus_grandstaff_lmx`, on GrandStaff's systems in LMX (zeus-grandstaff-lmx-1.0-2024-02-12);
`:zeus_camera_grandstaff_lmx`, on Camera GrandStaff's, distorted as if photographed
(zeus-camera-grandstaff-lmx-1.0-2024-02-12). All CC BY-SA 4.0, from the authors' releases (zeus-release and
grandstaff-models of github.com/ufal/olimpic-icdar24), their weights converted to safetensors.
"""
const ZEUS_MODELS = Dict(
	:zeus_olimpic => ZeusSource("zeus-olimpic-1.0-2024-02-12.tar.gz",
		"1a678540781a244124a9eb3c1e149d6f285a968e077ecd8a225301c9d4df7eaa"),
	:zeus_grandstaff_lmx => ZeusSource("zeus-grandstaff-lmx-1.0-2024-02-12.tar.gz",
		"0552a08ac3ab0f6b380528222d827e71f7445c1ea6ae63c32d25158c8d0476e8"),
	:zeus_camera_grandstaff_lmx => ZeusSource("zeus-camera-grandstaff-lmx-1.0-2024-02-12.tar.gz",
		"b267b9e09c0b18f0b0ec4267d53f5e435d1eb73ce740bf90d38cdf7d555ce0a1"),
)

"""The files of a Zeus model Hathor reads from its archive."""
const ZEUS_FILES = ("options.json", "tags.txt", "weights.safetensors", "README.md", "LICENSE", "NOTICE.md")

"""
	download_zeus(name = :zeus_olimpic; folder = joinpath(models_folder(), ...)) -> folder

The model `name` of [`ZEUS_MODELS`](@ref), downloaded from Hathor's release on GitHub unless it is in `folder`
already, its archive checked by its SHA-256 and unpacked: its options, its tags (the LMX tokens it writes), its weights,
its README, its licence and the notice of the conversion of its weights.
"""
function download_zeus(name::Symbol = :zeus_olimpic;
		folder::AbstractString = joinpath(models_folder(), replace(String(name), '_' => '-')))
	haskey(ZEUS_MODELS, name) || throw(ArgumentError("Hathor has no Zeus model named $(name); it has $(join(sort!(collect(keys(ZEUS_MODELS))), ", "))."))
	all(file -> isfile(joinpath(folder, file)), ZEUS_FILES) && return folder
	source = ZEUS_MODELS[name]
	url = "https://github.com/Trumpingtons/Hathor.jl/releases/download/models-1/$(source.archive)"
	bytes = take!(Downloads.download(url, IOBuffer(); headers = ["User-Agent" => "Hathor.jl (https://github.com/Trumpingtons/Hathor.jl)"]))
	bytes2hex(SHA.sha256(bytes)) == source.sha256 || error("$(source.archive) downloaded with a SHA-256 other than $(source.sha256).")
	mkpath(folder)
	mktempdir() do unpacking
		Tar.extract(header -> header.type == :directory || header.type == :file && basename(header.path) in ZEUS_FILES,
			GzipDecompressorStream(IOBuffer(bytes)), unpacking)
		for (root, _, files) in walkdir(unpacking), file in files
			file in ZEUS_FILES && cp(joinpath(root, file), joinpath(folder, file); force = true)
		end
	end
	all(file -> isfile(joinpath(folder, file)), ZEUS_FILES) || error("$(source.archive) lacks one of $(join(ZEUS_FILES, ", ")).")
	folder
end

"""A convolution of 3 by 3 without bias and the batch normalisation after it, as a scale and a shift of each channel."""
struct ZeusConvolution
	kernel::Array{Float32, 4}   # (kernel width, kernel height, inputs, outputs)
	scale::Vector{Float32}
	shift::Vector{Float32}
	stride::Int
end

"""
A stage of Zeus's encoder: a block that halves the image's width and height, its shortcut a convolution of stride 2,
then blocks of two convolutions whose shortcut is their input.
"""
struct ZeusStage
	shortcut::ZeusConvolution
	blocks::Vector{Tuple{ZeusConvolution, ZeusConvolution}}
end

"""
	ZeusModel

A Zeus model ([`load_zeus`](@ref)): its encoder, a convolution and stages of residual blocks, each stage halving the
image, then bidirectional LSTMs along the width whose two directions are summed; its decoder, an LSTM cell with Bahdanau's
attention on the encoder's columns, which writes a token at a time; `tags`, the tokens of LMX it writes, `height`, the
height the system is scaled to, and `max_width`, the most it is scaled to in width (0 for no limit).
"""
struct ZeusModel
	first::Array{Float32, 4}
	stages::Vector{ZeusStage}
	encoders::Vector{Seshat.BidirectionalLSTM}
	embedding::Matrix{Float32}          # (dimension, tokens + 1): a column for each token, the end first
	project_encoded::Matrix{Float32}
	project_encoded_bias::Vector{Float32}
	project_state::Matrix{Float32}       # of the cell's hidden state and memory, one after the other
	project_state_bias::Vector{Float32}
	score::Vector{Float32}
	score_bias::Float32
	cell::Seshat.LSTMDirection
	output::Matrix{Float32}
	output_bias::Vector{Float32}
	tags::Vector{String}
	height::Int
	max_width::Int
	timestep_width::Int
	name::String
end

"""
	load_zeus(name = :zeus_olimpic) -> ZeusModel
	load_zeus(folder) -> ZeusModel

A Zeus model of [`ZEUS_MODELS`](@ref), downloaded if need be ([`download_zeus`](@ref)), or from a `folder` with its
`options.json`, `tags.txt` and `weights.safetensors`: the encoder and decoder that `zeus.py` builds from the options,
with the weights Keras saved, by their names in its file.
"""
load_zeus(name::Symbol = :zeus_olimpic) = load_zeus(download_zeus(name))

function load_zeus(folder::AbstractString)
	options = JSON.parsefile(joinpath(folder, "options.json"))
	tags = readlines(joinpath(folder, "tags.txt"))
	path = joinpath(folder, "weights.safetensors")
	file = Seshat.read_safetensors(read(path), path)[2]
	names = collect(keys(file))
	# the parts of the names of the tensors below `prefix`, at `depth`, as the groups of Keras's file held them
	parts(prefix, depth) = unique(split(n, '/')[depth] for n in names if startswith(n, prefix))
	let
		tensor(name) = torch_array(file, name)
		# Keras's kernels (height, width, inputs, outputs) read as (outputs, inputs, width, height)
		kernel(i) = permutedims(tensor("model_1/conv2d$(i == 0 ? "" : "_$(i)")/kernel:0"), (3, 4, 2, 1))
		convolutions, norms = Ref(0), Ref(-1)
		function convolution(stride)
			convolutions[] += 1
			norms[] += 1
			norm = "model_1/batch_normalization$(norms[] == 0 ? "" : "_$(norms[])")"
			# Keras's batch normalisation, of ε = 0.001
			scale = tensor("$(norm)/gamma:0") ./ sqrt.(tensor("$(norm)/moving_variance:0") .+ 1f-3)
			ZeusConvolution(kernel(convolutions[]), scale, tensor("$(norm)/beta:0") .- tensor("$(norm)/moving_mean:0") .* scale, stride)
		end
		stages = map(1:options["cnn_stages"]) do _
			# in the order zeus.py makes them: the shortcut, the block's two convolutions, then the other blocks'
			shortcut = convolution(2)
			blocks = [(convolution(2), convolution(1))]
			for _ in 2:options["cnn_resblocks"]
				push!(blocks, (convolution(1), convolution(1)))
			end
			ZeusStage(shortcut, blocks)
		end
		groups = sort!(parts("model_1/bidirectional", 2); by = k -> k == "bidirectional" ? 0 : parse(Int, split(k, '_')[2]))
		length(groups) == options["rnn_layers"] || error("$(folder): $(length(groups)) LSTMs, not the $(options["rnn_layers"]) of its options.")
		direction(group, side) = begin
			layer = only(filter(k -> startswith(k, side), parts("model_1/$(group)/", 3)))
			cell = only(parts("model_1/$(group)/$(layer)/", 4))
			p = "model_1/$(group)/$(layer)/$(cell)"
			Seshat.LSTMDirection(tensor("$(p)/kernel:0"), tensor("$(p)/recurrent_kernel:0"), tensor("$(p)/bias:0"))
		end
		encoders = [Seshat.BidirectionalLSTM(direction(g, "forward"), direction(g, "backward")) for g in groups]
		options["rnn_layers_decoder"] == 1 || error("$(folder): a decoder of $(options["rnn_layers_decoder"]) cells; Hathor reads Zeus's of one.")
		attention = "rnn/rnn/with_attention"
		cell = only(parts("$(attention)/lstm_cell", 4))
		output = only(parts("dense", 1))
		ZeusModel(tensor("model_1/conv2d/kernel:0") |> k -> permutedims(k, (3, 4, 2, 1)), stages, encoders,
			tensor("embedding/embedding/embeddings:0"),
			tensor("rnn/dense/kernel:0"), tensor("rnn/dense/bias:0"),
			tensor("$(attention)/dense_1/kernel:0"), tensor("$(attention)/dense_1/bias:0"),
			vec(tensor("$(attention)/dense_2/kernel:0")), only(tensor("$(attention)/dense_2/bias:0")),
			Seshat.LSTMDirection(tensor("$(attention)/$(cell)/kernel:0"), tensor("$(attention)/$(cell)/recurrent_kernel:0"),
				tensor("$(attention)/$(cell)/bias:0")),
			tensor("$(output)/$(output)/kernel:0"), tensor("$(output)/$(output)/bias:0"),
			tags, options["height"], something(get(options, "max_width", nothing), 0), options["timestep_width"], basename(normpath(folder)))
	end
end

"""
The weights of a resampling of `n` values into `m` by TensorFlow's bilinear filter with antialiasing (`ScaleAndTranslate`
with its triangle kernel): each output's centre placed in the input, the triangle widened by the reduction when the
values are reduced, the weights of the inputs it covers summing to 1. A matrix (m, n).
"""
function zeus_resampling(n::Int, m::Int)
	weights = zeros(Float64, m, n)
	scale = m / n
	width = max(1 / scale, 1.0)
	for i in 1:m
		centre = (i - 0.5) / scale
		lo, hi = max(ceil(Int, centre - width - 0.5), 0), min(floor(Int, centre + width - 0.5), n - 1)
		for j in lo:hi
			weights[i, j + 1] = max(0.0, 1 - abs((j + 0.5 - centre) / width))
		end
		total = sum(view(weights, i, :))
		total > 0 && (weights[i, :] ./= total)
	end
	Float32.(weights)
end

"""
	zeus_image(model, image) -> Matrix{Float32}

A system as Zeus reads it, (width, height), from its grey values from 0 (black) to 1 (white): scaled, its proportions
kept, to the model's height or, for a model with a largest width, to fit that width when it is the smaller scale, by
TensorFlow's bilinear filter with antialiasing, as `tf.image.resize` scales it; a system less high than the model's
height padded below with zeros, as a batch of the authors' pads it. `image` is a path or Seshat's (bands, width,
height) bytes, as `read_image` gives them.
"""
zeus_image(model::ZeusModel, path::AbstractString) = zeus_image(model, read_image(path))

function zeus_image(model::ZeusModel, image::AbstractArray{UInt8, 3})
	bands, width, height = size(image)
	bands in (1, 3, 4) || error("An image of $(bands) bands; Hathor reads grey, RGB and RGBA images.")
	grey = Float32.(Seshat.grey(Array(image))) ./ 255f0
	# the scale, and the sides rounded halves to even, as tf.image.resize with preserve_aspect_ratio computes them
	scale = min(Float32(model.height) / height, model.max_width > 0 ? Float32(model.max_width) / width : Inf32)
	w, h = round(Int, scale * width), round(Int, scale * height)
	scaled = (w, h) == (width, height) ? grey : zeus_resampling(width, w) * grey * transpose(zeus_resampling(height, h))
	h >= model.height && return scaled
	padded = zeros(Float32, w, model.height)
	padded[:, 1:h] = scaled
	padded
end

"""The padding (before, after) of TensorFlow's `same` for a kernel of 3 along `n` values at `stride`."""
zeus_padding(n::Int, stride::Int) = stride == 1 ? (1, 1) : iseven(n) ? (0, 1) : (1, 1)

"""`x` (width, height, channels, 1) through a convolution of Zeus and its normalisation."""
function zeus_convolve(x::Array{Float32, 4}, c::ZeusConvolution)
	pad = (zeus_padding(size(x, 1), c.stride)..., zeus_padding(size(x, 2), c.stride)...)
	y = Seshat.convolution(x, c.kernel; stride = (c.stride, c.stride), pad)
	y .* reshape(c.scale, 1, 1, :) .+ reshape(c.shift, 1, 1, :)
end

"""The rectified linear unit."""
zeus_relu(x::Float32) = max(x, 0f0)

"""
	zeus_encode(model, image) -> Matrix{Float32}

The encoder's columns (dimension, steps) of a system prepared by [`zeus_image`](@ref): the convolutions, the columns of
the last stage as vectors of its rows and channels, and the bidirectional LSTMs, their directions summed, each after the
first added to its input.
"""
function zeus_encode(model::ZeusModel, image::AbstractMatrix{Float32})
	x = reshape(Array(image), size(image)..., 1, 1)
	pad = (zeus_padding(size(x, 1), 1)..., zeus_padding(size(x, 2), 1)...)
	x = Seshat.convolution(x, model.first; pad)
	for stage in model.stages
		shortcut = zeus_convolve(x, stage.shortcut)
		for (i, (a, b)) in enumerate(stage.blocks)
			residual = i == 1 ? shortcut : x
			x = zeus_relu.(zeus_convolve(zeus_relu.(zeus_convolve(x, a)), b) .+ residual)
		end
	end
	# each column as its rows' channels one after the other, as zeus.py reshapes (width, height, channels)
	steps, rows, channels = size(x, 1), size(x, 2), size(x, 3)
	columns = reshape(permutedims(view(x, :, :, :, 1), (3, 2, 1)), channels * rows, steps)
	hidden = nothing
	for (layer, lstm) in enumerate(model.encoders)
		input = layer == 1 ? columns : hidden
		y = lstm(reshape(permutedims(input), steps, 1, size(input, 1), 1))
		n = size(y, 3) ÷ 2
		summed = permutedims(view(y, :, 1, 1:n, 1) .+ view(y, :, 1, n + 1:2n, 1))
		hidden = layer == 1 ? summed : summed .+ input
	end
	hidden
end

"""
	zeus_decode(model, encoded; max_length = 700) -> Vector{Int}

The tokens Zeus writes from the encoder's columns, by greedy search, as its `decoder_inference`: from the start, which
is also the end (token 0), at each step the attention of the cell's last hidden state and memory on the columns, the
cell fed the last token's embedding and the attention, and the likeliest token, until the end or `max_length` tokens.
The tokens are numbered as the model's outputs, token `t` the tag `model.tags[t]`.
"""
function zeus_decode(model::ZeusModel, encoded::Matrix{Float32}; max_length::Int = 700)
	projected = model.project_encoded * encoded .+ model.project_encoded_bias
	n = length(model.cell.bias) ÷ 4
	h, c = zeros(Float32, n), zeros(Float32, n)
	tokens = Int[]
	token = 0
	scores = Vector{Float32}(undef, size(encoded, 2))
	for _ in 1:max_length
		state = model.project_state * vcat(h, c) .+ model.project_state_bias
		for t in axes(projected, 2)
			s = model.score_bias
			@inbounds for k in axes(projected, 1)
				s += model.score[k] * tanh(projected[k, t] + state[k])
			end
			scores[t] = s
		end
		attention = encoded * softmax!(scores)
		z = model.cell.input * vcat(view(model.embedding, :, token + 1), attention) .+ model.cell.recurrent * h .+ model.cell.bias
		# Keras's gates: input, forget, cell, output
		@views c .= sigmoid.(z[n + 1:2n]) .* c .+ sigmoid.(z[1:n]) .* tanh.(z[2n + 1:3n])
		@views h .= sigmoid.(z[3n + 1:4n]) .* tanh.(c)
		token = argmax(model.output * h .+ model.output_bias) - 1
		token == 0 && break
		push!(tokens, token)
	end
	tokens
end

"""
	read_system(model::ZeusModel, image; max_length = 700) -> (tokens, lmx)

A system of pianoform music read by Zeus: its tokens, numbered as the model's tags, and its Linearized MusicXML (LMX), the
tags joined by spaces, as the authors' `zeus.py` writes it; [`lmx_music_xml`](@ref) makes a MusicXML score of it.
`image` is a path or Seshat's (bands, width, height) bytes.
"""
function read_system(model::ZeusModel, image; max_length::Int = 700)
	tokens = zeus_decode(model, zeus_encode(model, zeus_image(model, image)); max_length)
	tokens, join((model.tags[t] for t in tokens), ' ')
end
