# License: GPL-3.0.
#
# Hathor's port of the staff-line removal of Gallego and Calvo-Zaragoza (2017), a selectional auto-encoder, from the
# code its authors publish with its weights (github.com/ajgallego/staff-lines-removal, at the commit 010bf73:
# utilAutoencoderModels.py, demo.py and utilDataGenerator.py), Copyright Antonio-Javier Gallego and Jorge
# Calvo-Zaragoza, licensed under the GNU General Public License, version 3. The files of src/staff_lines are this port
# and keep that licence; the rest of Hathor is MIT and only calls them. The weights are the authors' Keras file
# converted to safetensors, each tensor under its name and with its values unchanged, published with their licence
# in Hathor's release models-1.

"""
The model of Gallego and Calvo-Zaragoza for grey images, trained on the grey scores of the ICDAR/GREC 2013 staff
removal competition, at its authors' commit 010bf73 (model_weights_GR_256x256_s256_l3_f96_k5_se1_e200_b8_p25_esg.h5):
its archive in Hathor's release models-1 and the archive's SHA-256.
"""
const STAFF_LINES_MODEL = (archive = "staff-lines-removal-gr.tar.gz",
	sha256 = "7ca2820647015b47e7814d8b76da3589315454535a843cf54f0a7b7480649c91")

"""The files of the staff-line removal's archive: its weights, its licence and the notice of their conversion."""
const STAFF_LINES_FILES = ("weights.safetensors", "LICENSE", "NOTICE.md")

"""The side of the square windows the model reads a page in."""
const STAFF_LINES_WINDOW = 256

"""
	download_staff_lines(; folder) -> String

The path of the weights of Gallego and Calvo-Zaragoza's staff-line removal for grey images, downloaded from Hathor's
release on GitHub (4.3 MB) if they are not in `folder` already, the archive checked by its SHA-256 and unpacked with
the authors' licence and the notice of the weights' conversion.
"""
function download_staff_lines(; folder::AbstractString = joinpath(models_folder(), "staff-lines-removal-gr"))
	path = joinpath(folder, "weights.safetensors")
	all(file -> isfile(joinpath(folder, file)), STAFF_LINES_FILES) && return path
	url = "https://github.com/Trumpingtons/Hathor.jl/releases/download/models-1/$(STAFF_LINES_MODEL.archive)"
	bytes = take!(Downloads.download(url, IOBuffer(); headers = ["User-Agent" => "Hathor.jl (https://github.com/Trumpingtons/Hathor.jl)"]))
	bytes2hex(SHA.sha256(bytes)) == STAFF_LINES_MODEL.sha256 || error("$(STAFF_LINES_MODEL.archive) downloaded with a SHA-256 other than $(STAFF_LINES_MODEL.sha256).")
	mkpath(folder)
	mktempdir() do unpacking
		Tar.extract(GzipDecompressorStream(IOBuffer(bytes)), unpacking)
		for (root, _, files) in walkdir(unpacking), file in files
			file in STAFF_LINES_FILES && cp(joinpath(root, file), joinpath(folder, file); force = true)
		end
	end
	all(file -> isfile(joinpath(folder, file)), STAFF_LINES_FILES) || error("$(STAFF_LINES_MODEL.archive) lacks one of $(join(STAFF_LINES_FILES, ", ")).")
	path
end

"""
	StaffLineRemover

The selectional auto-encoder of Gallego and Calvo-Zaragoza (2017): on a window of 256 by 256 of a page in grey, three
convolutions of 96 filters of 5 by 5, each with ReLU and a max pooling of 2 by 2 (as Theano pools, a pixel earlier),
three more, each with ReLU and the image doubled by repeating its pixels, and a last convolution of one filter with a
sigmoid, the likelihood that each pixel is kept.
"""
struct StaffLineRemover
	kernels::Vector{Array{Float32, 4}}   # (kernel width, kernel height, inputs, outputs), as Seshat convolves
	biases::Vector{Vector{Float32}}
end

"""
	load_staff_lines(path = download_staff_lines()) -> StaffLineRemover

The staff-line removal of Gallego and Calvo-Zaragoza from its weights, by their names in the authors' Keras file. The
weights were made with Theano, whose convolutions turn their kernels round: each is turned round here, for Seshat's
convolutions do not.
"""
function load_staff_lines(path::AbstractString = download_staff_lines())
	names = ["conv1", "conv2", "conv3", "conv4", "conv5", "conv6", "convolution2d_1"]
	kernels, biases = Array{Float32, 4}[], Vector{Float32}[]
	tensors = Seshat.read_safetensors(read(path), path)[2]
	for name in names
		# Theano's (outputs, inputs, height, width), read with its sides the other way round
		kernel = torch_array(tensors, "$(name)/$(name)_W")
		push!(kernels, kernel[end:-1:1, end:-1:1, :, :])
		push!(biases, torch_array(tensors, "$(name)/$(name)_b"))
	end
	StaffLineRemover(kernels, biases)
end

"""
The max pooling of 2 by 2 of Keras's Theano backend, "same": the image padded by a row and a column of zeros on every
side and only the first half of the windows kept, so that each window covers a pixel and the one before it (none
before the first: 0, below every value after a ReLU).
"""
theano_maxpool(x::Array{Float32, 4}) = NNlib.maxpool(NNlib.pad_zeros(x, (1, 0, 1, 0); dims = (1, 2)), (2, 2))

function (model::StaffLineRemover)(x::Array{Float32, 4})
	layer(y, i) = Seshat.convolution(y, model.kernels[i]; pad = 2) .+ reshape(model.biases[i], 1, 1, :, 1)
	for i in 1:3
		x = theano_maxpool(NNlib.relu.(layer(x, i)))
	end
	for i in 4:6
		x = NNlib.upsample_nearest(NNlib.relu.(layer(x, i)), (2, 2))
	end
	sigmoid.(layer(x, 7))
end

"""
The left (or top) sides of the windows across `n` pixels, from 1, as the authors' `sliding_window` places them: one
every 256 pixels, the last, if it would pass the page, moved back to end a pixel before its edge.
"""
function staff_lines_windows(n::Int)
	n >= STAFF_LINES_WINDOW || throw(ArgumentError("A page of $(n) pixels across; the staff-line removal reads windows of $(STAFF_LINES_WINDOW)."))
	map(0:cld(n, STAFF_LINES_WINDOW) - 1) do k
		start = k * STAFF_LINES_WINDOW
		(start + STAFF_LINES_WINDOW > n ? n - 1 - STAFF_LINES_WINDOW : start) + 1
	end
end

"""
	remove_staff_lines(model::StaffLineRemover, page; threshold = 0.3, batch = 4) -> Matrix{UInt8}

The page in grey (width, height) without its staff lines, as the authors' `demo.py` gives it: read in windows of 256
by 256, each pixel of a window kept where the model's likelihood is above `threshold` and made black elsewhere, a
window that overlaps one before it taking its place; the pixels no window covers, the last column and row of a page
whose side is not a multiple of 256, as they are. `page` is a path or Seshat's (bands, width, height) bytes, made
grey as Pillow makes it. The threshold of the Ricordi archive is 0.3; Gallego and Calvo-Zaragoza report their grey
model at 0.1. `batch` windows are read at once.
"""
remove_staff_lines(model::StaffLineRemover, page::AbstractString; kwargs...) = remove_staff_lines(model, read_image(page); kwargs...)

function remove_staff_lines(model::StaffLineRemover, page::AbstractArray{UInt8, 3}; threshold::Real = 0.3, batch::Int = 2)
	grey = Seshat.grey(Array{UInt8, 3}(page))
	out = copy(grey)
	n = STAFF_LINES_WINDOW
	corners = [(x, y) for y in staff_lines_windows(size(grey, 2)) for x in staff_lines_windows(size(grey, 1))]
	for part in Iterators.partition(corners, batch)
		x = Array{Float32, 4}(undef, n, n, 1, length(part))
		for (b, (left, top)) in enumerate(part)
			x[:, :, 1, b] .= view(grey, left:left + n - 1, top:top + n - 1) ./ 255f0
		end
		likelihood = model(x)
		for (b, (left, top)) in enumerate(part), j in 1:n, i in 1:n
			out[left + i - 1, top + j - 1] = likelihood[i, j, 1, b] > threshold ? grey[left + i - 1, top + j - 1] : 0x00
		end
	end
	out
end
