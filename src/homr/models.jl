# License: AGPL-3.0, with the homr app permission.
#
# Part of Hathor's port of homr (github.com/liebharc/homr), Copyright the homr contributors, licensed under the GNU
# Affero General Public License, version 3, with the homr app permission (LICENSE_EXCEPTION.md of homr). The files of
# src/homr are this port and keep that licence; the rest of Hathor is MIT and only calls them. Uses homr
# (https://github.com/liebharc/homr), licensed under AGPL-3.0.
#
# homr model weights by the homr contributors, https://github.com/liebharc/homr, licensed under CC BY-SA 4.0.
#
# The models homr reads a page with, as homr's code at the commit 59b18cc names them (homr/segmentation/config.py,
# homr/transformer/configs.py, homr/staff_relations.py, homr/number_recognition.py), each published as a ZIP archive of
# one ONNX file in the release `onnx_checkpoints` of homr's repository.

"""A model of homr: the ZIP archive it is published in, with the SHA-256 of the archive, and the ONNX file it holds."""
struct HomrModel
	archive::String
	sha256::String
	file::String
end

"""
The models homr reads a page with, by their part: `:segnet`, which marks the pixels of each kind of symbol on a page;
`:encoder` and `:decoder`, the Transformer that reads one stave; `:staff_relations` and `:staff_pieces`, which say which
staves belong together; `:numbers`, which reads numbers on the page. The weights are the homr contributors', CC BY-SA 4.0.
"""
const HOMR_MODELS = Dict(
	:segnet => HomrModel("segnet_308-3296ccd40960f90ca6ab9c035cca945675d30a0f.zip",
		"1d4277354a8397a6830ef1279232e6d989c2d254b7451525e53ff3d3754b1f70", "segnet_308-3296ccd40960f90ca6ab9c035cca945675d30a0f.onnx"),
	:encoder => HomrModel("encoder_pytorch_model_617-b37c78a93962ecd3b4d64c17c1e4e9452e695497.zip",
		"788a5a12836a4ec650ce1003f804ca9bcedfef748a2731bae403fd7be950cf89", "encoder_pytorch_model_617-b37c78a93962ecd3b4d64c17c1e4e9452e695497.onnx"),
	:decoder => HomrModel("decoder_pytorch_model_617-b37c78a93962ecd3b4d64c17c1e4e9452e695497.zip",
		"92de68e9e5c83164e23c65b8e07f6ace3cc8df86eac26635bceeed7e6a33c978", "decoder_pytorch_model_617-b37c78a93962ecd3b4d64c17c1e4e9452e695497.onnx"),
	:staff_relations => HomrModel("staff_relations_pdmx2-cc40992a36690003f7ed2bebe197016f19242fa6.zip",
		"d661c4c5b01d59e5a7a62d5d2f6e85ca59f511f752803fccbb71ec1fdc637034", "staff_relations_pdmx2-cc40992a36690003f7ed2bebe197016f19242fa6.onnx"),
	:staff_pieces => HomrModel("staff_pieces_h1-165e413e0edb2d8d2486e2bface8f345e6641ec9.zip",
		"fab3364f98cb161ca7bbbd4ad71f0770b038b92a319a9fdd4604c3c745e34eb3", "staff_pieces_h1-165e413e0edb2d8d2486e2bface8f345e6641ec9.onnx"),
	:numbers => HomrModel("numbers_v1.zip",
		"9e110413494360be33db1653a403df90085f2cf3e73e6b34cfa7519fdd027473", "numbers_v1.onnx"),
)

"""
	download_homr(parts = keys(HOMR_MODELS); folder = joinpath(models_folder(), "homr")) -> folder

The ONNX files of homr's models `parts` ([`HOMR_MODELS`](@ref)) in `folder`: each archive downloaded from homr's release
`onnx_checkpoints` unless its file is there already, checked by its SHA-256, and its file taken out of it.
"""
function download_homr(parts = keys(HOMR_MODELS); folder::AbstractString = joinpath(models_folder(), "homr"))
	mkpath(folder)
	for part in parts
		haskey(HOMR_MODELS, part) || throw(ArgumentError("homr has no model $(part); it has $(join(sort!(collect(keys(HOMR_MODELS))), ", "))."))
		model = HOMR_MODELS[part]
		isfile(joinpath(folder, model.file)) && continue
		url = "https://github.com/liebharc/homr/releases/download/onnx_checkpoints/$(model.archive)"
		bytes = take!(Downloads.download(url, IOBuffer(); headers = ["User-Agent" => "Hathor.jl (https://github.com/Trumpingtons/Hathor.jl)"]))
		bytes2hex(SHA.sha256(bytes)) == model.sha256 || error("$(model.archive) downloaded with a SHA-256 other than $(model.sha256).")
		files = zip_files(bytes, model.archive)
		name = findfirst(n -> basename(n) == model.file, collect(keys(files)))
		name === nothing && error("$(model.archive) holds no $(model.file).")
		write(joinpath(folder, model.file), files[collect(keys(files))[name]])
	end
	folder
end
