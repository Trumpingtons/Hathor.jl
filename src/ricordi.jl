# The classifiers of the manuscripts of the Archivio Storico Ricordi (Simonetta, Mondal, Ludovico and Ntalampiras,
# 2024), as their authors trained and tested them (zenodo.org/records/11186096, Handwritten Opera OMR 1.0.0, CC BY-SA
# 4.0: OMR_Binary.ipynb and OMR_Multiclass.ipynb of its archive, MIT License): torchvision's DenseNet-121, ResNet-50
# and GoogLeNet ([`TorchvisionDenseNet`](@ref), [`TorchvisionResNet`](@ref), [`TorchvisionGoogLeNet`](@ref)), each
# fine-tuned from ImageNet to say what a blob holds, a piece of ink cut from a page whose staff lines were removed:
# music or not (binary), or one of 11 classes (multiclass).

"""Where a file of the Ricordi archive is in its ZIP, as its central directory gives it, and the file's SHA-256."""
struct RicordiFile
	entry::ZipEntry
	sha256::String
end

"""The archive of the Ricordi dataset at Zenodo, its code and weights among its 198,159 blobs, and its size."""
const RICORDI_ARCHIVE = ("https://zenodo.org/records/11186096/files/RicordiArchiveOMR.zip?download=1", 8387767751)

ricordi_file(name, crc, compressed, size, offset, sha) = RicordiFile(ZipEntry("omr/$(name)", 8, crc, compressed, size, offset), sha)

"""
The weights of the Ricordi classifiers, by task (`:binary`, `:multiclass`) and network (`:densenet`, `:resnet`,
`:googlenet`), the authors' state dictionaries `model_state_<task>_<0, 1, 2>.pt`, in the order they trained them.
"""
const RICORDI_MODELS = Dict(
	(:binary, :densenet) => ricordi_file("model_state_binary_0.pt", 0xe0f3a3b9, 26428706, 28437731, 7244458628,
		"0e23039591bb158febf4288069d5bf4ddccf436d578b35b9ce95ca5c21d5a40a"),
	(:binary, :resnet) => ricordi_file("model_state_binary_1.pt", 0x617115d4, 87510333, 94370342, 87578737,
		"1eb7af8f85cc59b561208533be0f73e16caad07e387fde6773977b14c1d39332"),
	(:binary, :googlenet) => ricordi_file("model_state_binary_2.pt", 0x3eb7747a, 20904382, 22590702, 338889082,
		"69f6993d4ad58ec56288c5ad41ee929a958b54b8161ae310e4f9209bb69f506f"),
	(:multiclass, :densenet) => ricordi_file("model_state_multiclass_0.pt", 0x1b2bea1f, 26463123, 28477583, 7270887419,
		"5bc6924bada8dd15d95e78c5ac4cd5d60dcf9d286f82de9ed6cd7dff06228f31"),
	(:multiclass, :resnet) => ricordi_file("model_state_multiclass_1.pt", 0xae7b274b, 87578586, 94445430, 62,
		"799c5900aad87edcc9cd0e2bfd428ee4557d66b0d9c2a4935022705b1dd2bba3"),
	(:multiclass, :googlenet) => ricordi_file("model_state_multiclass_2.pt", 0xd5417d58, 20938673, 22629022, 359863279,
		"33e92da5e1ff205f04179cb81430599fb9db0175939cef59f2b9e22757b83efe"),
)

"""
The classes of each task, in the order of the networks' outputs: the names of the dataset's folders, sorted as
torchvision's `ImageFolder` sorts them.
"""
const RICORDI_CLASSES = Dict(
	:binary => ["irrelevant", "relevant"],
	:multiclass => ["Blurr or multiple categories (no music signs)", "Erasure", "Key(s) (whole(s) or nearly)", "Manuscript Text",
		"More categories (with at least one musical sign)", "Multiple notes or chords", "Other (without musical markings)",
		"Page border", "Printed Text", "Remaining", "Single note (with at least the head)"],
)

"""
The bytes in `range` (counted from 1) of the file at `url`, by a request for that range; asked again, after 2, 4, 8,
... seconds, when the server answers that it has had too many requests (429), up to `tries` times.
"""
function ranged_bytes(url::AbstractString, range::UnitRange{<:Integer}; tries::Int = 6)
	for attempt in 1:tries
		io = IOBuffer()
		try
			Downloads.download(url, io; headers = ["Range" => "bytes=$(first(range) - 1)-$(last(range) - 1)",
				"User-Agent" => "Hathor.jl (https://github.com/Trumpingtons/Hathor.jl)"])
		catch err
			err isa Downloads.RequestError && err.response.status == 429 && attempt < tries || rethrow()
			sleep(2^attempt)
			continue
		end
		bytes = take!(io)
		length(bytes) == length(range) || error("$(url) gave $(length(bytes)) bytes for a range of $(length(range)).")
		return bytes
	end
end

"""
	download_ricordi(task = :binary, network = :densenet; folder = joinpath(models_folder(), "ricordi")) -> path

The weights of the Ricordi classifier of `task` and `network` ([`RICORDI_MODELS`](@ref)), taken from the archive at
Zenodo by the bytes of that file alone, unless they are in `folder` already, checked by their CRC-32 and SHA-256.
"""
function download_ricordi(task::Symbol = :binary, network::Symbol = :densenet; folder::AbstractString = joinpath(models_folder(), "ricordi"))
	haskey(RICORDI_MODELS, (task, network)) || throw(ArgumentError("The Ricordi classifiers are of the tasks :binary and :multiclass and the networks :densenet, :resnet and :googlenet, not $(task) and $(network)."))
	file = RICORDI_MODELS[(task, network)]
	path = joinpath(folder, basename(file.entry.name))
	isfile(path) && bytes2hex(open(SHA.sha256, path)) == file.sha256 && return path
	url, _ = RICORDI_ARCHIVE
	bytes = zip_content(range -> ranged_bytes(url, range), file.entry, "the Ricordi archive")
	bytes2hex(SHA.sha256(bytes)) == file.sha256 || error("$(file.entry.name) of the Ricordi archive has a SHA-256 other than $(file.sha256).")
	mkpath(folder)
	write(path, bytes)
	path
end

"""
	RicordiClassifier

A classifier of the Ricordi archive ([`load_ricordi`](@ref)): its network, the classes of its outputs, its task and
the name of its network.
"""
struct RicordiClassifier{N}
	network::N
	classes::Vector{String}
	task::Symbol
	name::Symbol
end

"""
	load_ricordi(task = :binary, network = :densenet) -> RicordiClassifier

The classifier of the Ricordi archive of `task` (`:binary`: irrelevant or relevant, the noise of digitisation or
music; `:multiclass`: one of 11 classes) and `network` (`:densenet`, `:resnet` or `:googlenet`), downloaded if need be
([`download_ricordi`](@ref)).
"""
function load_ricordi(task::Symbol = :binary, network::Symbol = :densenet)
	tensors = Seshat.read_pytorch(download_ricordi(task, network))
	net = network === :densenet ? TorchvisionDenseNet(tensors) : network === :resnet ? TorchvisionResNet(tensors) : TorchvisionGoogLeNet(tensors)
	length(net.bias) == length(RICORDI_CLASSES[task]) || error("The $(network) of the $(task) task has $(length(net.bias)) outputs, not $(length(RICORDI_CLASSES[task])).")
	RicordiClassifier(net, RICORDI_CLASSES[task], task, network)
end

"""
	ricordi_image(image) -> Array{Float32, 4}

A blob as the authors' `transform_test` gives it to the networks, (256, 256, 3, 1): in RGB, scaled to 256 by 256 by
Pillow's bilinear filter, blurred by a Gaussian of 3 by 3 of σ 1.5 (its edges reflected), its contrast raised by 1.5
about the mean of its grey, each step giving bytes as Pillow's images are, then from 0 to 1 and normalised by
ImageNet's means and deviations. `image` is a path or Seshat's (bands, width, height) bytes; a grey PNG of 16 bits,
as the dataset's blobs are, is read as Pillow reads it: its values above 255 made 255.
"""
ricordi_image(path::AbstractString) = ricordi_image(ricordi_bytes(path))

"""A value of 16 bits as Pillow's RGB of a grey image of 16 bits gives it: as it is up to 255, 255 above."""
pillow_byte(v::UInt16) = v <= 0x00ff ? UInt8(v) : 0xff

"""
The image at `path` as bytes (bands, width, height), as Pillow's `convert("RGB")` gives the authors' blobs: a grey
PNG of 16 bits opened in Pillow's mode I;16, its values from 0 to 255 kept and every higher one made 255; any other
image as `read_image` reads it.
"""
function ricordi_bytes(path::AbstractString)
	image = Seshat.FileIO.load(path)
	# where Seshat's bytes scale 16 bits to 8
	if eltype(image) <: Seshat.ColorTypes.AbstractGray && Seshat.ColorTypes.eltype(eltype(image)) == Seshat.FixedPointNumbers.N0f16
		height, width = size(image)
		bytes = Array{UInt8}(undef, 1, width, height)
		for y in 1:height, x in 1:width
			bytes[1, x, y] = pillow_byte(reinterpret(Seshat.ColorTypes.gray(image[y, x])))
		end
		return bytes
	end
	read_image(path)
end

function ricordi_image(image::AbstractArray{UInt8, 3})
	bands = size(image, 1)
	bands in (1, 2, 3, 4) || error("An image of $(bands) bands; Hathor reads grey and RGB images, with or without alpha.")
	channels = bands <= 2 ? [image[1, :, :] for _ in 1:3] : [image[c, :, :] for c in 1:3]
	scaled = [Seshat.resize(Matrix{UInt8}(c), 256, 256; filter = :bilinear) for c in channels]
	# torchvision's gaussian_blur: the kernel of x = -1, 0, 1, normalised, along both sides, the edges reflected
	kernel = exp.(-0.5 .* ((-1:1) ./ 1.5) .^ 2)
	kernel ./= sum(kernel)
	reflect(i, n) = i < 1 ? 2 - i : i > n ? 2n - i : i
	blurred = map(scaled) do c
		w, h = size(c)
		across = [sum(kernel[k + 2] * c[reflect(x + k, w), y] for k in -1:1) for x in 1:w, y in 1:h]
		[round(UInt8, clamp(sum(kernel[k + 2] * across[x, reflect(y + k, h)] for k in -1:1), 0, 255)) for x in 1:w, y in 1:h]
	end
	# Pillow's ImageEnhance.Contrast: each value moved from the mean of the image's grey by 1.5 times its distance
	rgb = permutedims(cat(blurred...; dims = 3), (3, 1, 2))
	mean_grey = round(Int, sum(Int, Seshat.grey(rgb)) / (256 * 256))
	contrasted = [round(UInt8, clamp(mean_grey + 1.5 * (Int(c[x, y]) - mean_grey), 0, 255)) for c in blurred, x in 1:256, y in 1:256]
	mean, std = (0.485f0, 0.456f0, 0.406f0), (0.229f0, 0.224f0, 0.225f0)
	x = Array{Float32, 4}(undef, 256, 256, 3, 1)
	for c in 1:3, j in 1:256, i in 1:256
		x[i, j, c, 1] = (contrasted[c, i, j] / 255f0 - mean[c]) / std[c]
	end
	x
end

"""
	classify_blob(model::RicordiClassifier, image) -> (class, probabilities, confidence)

What a blob holds, by a Ricordi classifier: the likeliest of its classes, the probabilities of all of them (the
softmax of its outputs), and the authors' confidence, 1 less the entropy of the probabilities divided by the most it
can be, the logarithm of the number of classes. `image` is a path or Seshat's (bands, width, height) bytes.
"""
function classify_blob(model::RicordiClassifier, image)
	logits = vec(model.network(ricordi_image(image)))
	p = exp.(logits .- maximum(logits))
	p ./= sum(p)
	entropy = -sum(q * log(min(1f0, q + 1f-10)) for q in p) / log(Float32(length(p)))
	model.classes[argmax(p)], p, 1 - entropy
end

"""
	RicordiBlob

A blob of a page, as the authors' `preprocess.py` cuts it: `image`, its bytes (1, width, height) as their classifiers
read the PNG they save it in; `box`, the pixels of the page it covers (left, top, right, bottom, from 1); and
`sigma`, the scale of the Gaussian that found it.
"""
struct RicordiBlob
	image::Array{UInt8, 3}
	box::NTuple{4, Int}
	sigma::Float64
end

"""
	ricordi_blobs(remover::StaffLineRemover, page; threshold = 0.3) -> Vector{RicordiBlob}

The blobs of a page of a manuscript, as the authors of the Ricordi classifiers make them: the staff lines removed
([`remove_staff_lines`](@ref), at `threshold`); the blobs of what is left found by differences of Gaussians of σ
from 10 to 50, above 0.1 ([`Hathor.gaussian_blobs`](@ref)), the strongest first; each cut as a square of twice its
σ, rounded, about its centre, kept within the page; its contrast stretched from its darkest to its lightest pixel
over 16 bits, as they save it, and read as Pillow reads it, the values above 255 made 255. Each blob can be given
to [`classify_blob`](@ref). `page` is a path or Seshat's (bands, width, height) bytes. The authors save the page
without its staff lines as a JPEG and read it back before they cut it; here it is cut as it is.
"""
function ricordi_blobs(remover::StaffLineRemover, page; threshold::Real = 0.3)
	staffless = remove_staff_lines(remover, page isa AbstractString ? read_image(page) : page; threshold)
	[ricordi_cut(staffless, blob) for blob in gaussian_blobs(staffless ./ 255; min_sigma = 10, max_sigma = 50, threshold = 0.1)]
end

"""
The blob (x, y, σ) of a page without its staff lines, as the authors' `preprocess.py` cuts and saves it and their
classifiers read it: a square of twice σ (rounded) about its centre, kept within the page, its contrast stretched over
16 bits, then read as Pillow reads it.
"""
function ricordi_cut(staffless::AbstractMatrix{UInt8}, (x, y, sigma)::NTuple{3, Float64})
	w, h = size(staffless)
	r = round(Int, sigma)
	# the authors' rows and columns from 0, centre c - r to c + r - 1: from 1, the same
	left, right = max(1, Int(x) - r), min(w, Int(x) + r - 1)
	top, bottom = max(1, Int(y) - r), min(h, Int(y) + r - 1)
	cut = staffless[left:right, top:bottom]
	low, high = extrema(cut)
	# scikit-image's rescale_intensity and img_as_uint: from 0 to 65535, rounded; a blob of one value is 0 where it is
	# 0 and 65535 elsewhere
	wide = low == high ? [v == 0 ? 0x0000 : 0xffff for v in cut] :
		[round(UInt16, 65535 * (Int(v) - low) / (Int(high) - low)) for v in cut]
	RicordiBlob(reshape(pillow_byte.(wide), 1, size(cut)...), (left, top, right, bottom), sigma)
end

classify_blob(model::RicordiClassifier, blob::RicordiBlob) = classify_blob(model, blob.image)
