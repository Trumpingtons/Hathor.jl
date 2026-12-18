# PrIMuS, the Printed Images of Music Staves (Calvo-Zaragoza and Rizo, 2018, https://grfia.dlsi.ua.es/primus/):
# 87,678 incipits of the RISM catalogue, engraved by Verovio, each a folder holding its image of one stave (.png) and
# its music in the agnostic encoding (.agnostic, a symbol's shape and place on the stave), the semantic encoding
# (.semantic, what it means), MEI (.mei), MIDI (.mid) and Plaine & Easie (regular_pae.pae). The tokens of an encoding
# are separated by tabs, and none holds a space.

"""The address of PrIMuS's archive, 274 MB, from its authors' page."""
const PRIMUS_ADDRESS = "https://grfia.dlsi.ua.es/primus/packages/primusCalvoRizoAppliedSciences2018.tgz"

"""The User-Agent of Hathor's downloads."""
const HATHOR_AGENT = "Hathor.jl (https://github.com/Trumpingtons/Hathor.jl)"

"""
	Stave

One stave of a dataset: its name (`id`, the incipit's, as `000104290-1_1_1`), its image file (`image`), and its music
as the tokens of the agnostic encoding (`agnostic`: each symbol's shape and its place on the stave, as
`note.eighth-L4`) and of the semantic encoding (`semantic`: what it means, as `note-Bb4_eighth`).
"""
struct Stave
	id::String
	image::String
	agnostic::Vector{String}
	semantic::Vector{String}
end

Base.show(io::IO, stave::Stave) =
	print(io, "Stave(", repr(stave.id), ", ", length(stave.agnostic), " agnostic and ", length(stave.semantic), " semantic tokens)")

"""
	download_primus(folder) -> folder

PrIMuS in `folder`, made when it is not there: its archive ([`PRIMUS_ADDRESS`](@ref)) downloaded as `primus.tgz`,
unless it is there, and unpacked into `folder`, unless an earlier call unpacked it (the file `unpacked` records
that). The incipits are then in folders `package_aa` and `package_ab` of `folder`, which [`primus_staves`](@ref) reads.
The archive was packed on a Mac, and holds beside four of each incipit's files a file of its Mac metadata (its name
the file's, after `._`), 350,712 in all, which are left out.

A folder synced by iCloud Drive, as `~/Documents` often is, takes a long while to upload PrIMuS's 526,068 files, and
may leave them on the cloud alone: a folder whose name ends in `.nosync` (`primus.nosync`) is not synced.
"""
function download_primus(folder::AbstractString)
	mkpath(folder)
	archive = joinpath(folder, "primus.tgz")
	if !isfile(archive)
		partial = archive * ".part"
		Downloads.download(PRIMUS_ADDRESS, partial; headers = ["User-Agent" => HATHOR_AGENT])
		mv(partial, archive; force = true)
	end
	done = joinpath(folder, "unpacked")
	if !isfile(done)
		# the archive's files alone, no links, unpacked into a folder of their own, then moved into `folder`
		unpacking = mktempdir(folder)
		open(archive) do io
			Tar.extract(header -> header.type == :directory || header.type == :file && !startswith(basename(header.path), "._"),
				GzipDecompressorStream(io), unpacking)
		end
		for name in readdir(unpacking)
			mv(joinpath(unpacking, name), joinpath(folder, name); force = true)
		end
		rm(unpacking; recursive = true)
		write(done, "PrIMuS unpacked from primus.tgz\n")
	end
	folder
end

"""The tokens of an encoding's file: those between its tabs and line breaks, without the empty ones."""
encoding_tokens(path::AbstractString) = [String(t) for t in split(read(path, String), ('\t', '\n', '\r')) if !isempty(t)]

"""
The incipits of PrIMuS whose semantic encoding has a key signature its image does not show: their Plaine & Easie
source changes or restates the key (`\$`) after a clef in the middle of the stave or after a bar line, or gives it
malformed at the start, which Verovio engraved without a key signature or naturals. In two of them (`000123589-22_1_1`,
`000125653-1_1_1`) the change to C major makes notes natural that the image shows flat or sharp by the earlier key.
"""
const UNDRAWN_KEY_CHANGES = Set(["000100284-1_1_1", "000103367-1_1_1", "000116598-1_1_1", "000123589-22_1_1",
	"000124645-10_1_1", "000125653-1_1_1", "000132552-1_1_1", "000140686-1_2_1", "201009217-1_5_1"])

"""
The agnostic tokens of `stave` with each note or grace note labelled as drawn in a beam group without a beam
(`note.beamedRight0`, `beamedBoth0`, `beamedLeft0`) given the plain shape of its duration in the semantic encoding
(`note.half`), at its place. Its Plaine & Easie source puts the note in a beam group, which Verovio draws without a beam
when it is longer than a quaver, its head open or filled as its duration's: the agnostic encoding labels it
alike whatever its duration, crotchet, minim, semibreve or breve. A stave whose notes and rests do not pair one to one
in the two encodings is left as it is.
"""
function plain_beamless(stave::Stave)
	events(tokens, pattern) = findall(t -> occursin(pattern, t), tokens)
	drawn, meant = events(stave.agnostic, r"^(note|gracenote|rest)\."), events(stave.semantic, r"^(note|gracenote|rest)-")
	length(drawn) == length(meant) || return stave.agnostic
	agnostic = copy(stave.agnostic)
	for (k, j) in zip(drawn, meant)
		m = match(r"^(note|gracenote)\.beamed(?:Left|Right|Both)0-(.*)$", agnostic[k])
		m === nothing && continue
		duration = match(r"_([a-z_]+?)(?:\.|_fermata|$)", stave.semantic[j])[1]
		agnostic[k] = m[1] * "." * duration * "-" * m[2]
	end
	agnostic
end

"""
	primus_staves(folder; corrected = true) -> Vector{Stave}

The staves of PrIMuS in `folder` ([`download_primus`](@ref)), in the order of their names: every folder below `folder`
holding an image (`.png`) with its `.agnostic` and `.semantic` files of the same name, each a [`Stave`](@ref). The
first call writes them to `staves.tsv` in `folder`, one line a stave (its name, its image's path within `folder`, and
its agnostic and semantic tokens, as published, each separated by spaces), which later calls read in place of the
175,356 files of the encodings.

`corrected` makes the encodings say what the images show, where PrIMuS's do not:

- the 338 notes labelled in the agnostic encoding as drawn in a beam group without a beam (`note.beamedRight0`), which
  are crotchets, minims, semibreves or a breve, each drawn as such, are given the plain shape of their duration
  (`note.half`), as a note of that duration drawn alone is labelled;
- the 9 incipits whose semantic encoding has a key signature their image does not show (`UNDRAWN_KEY_CHANGES`) are
  left out.

With `corrected = false`, the staves are PrIMuS's as published, for results to compare with those published on it.
"""
function primus_staves(folder::AbstractString; corrected::Bool = true)
	staves = published_staves(folder)
	corrected || return staves
	[Stave(s.id, s.image, plain_beamless(s), s.semantic) for s in staves if !(s.id in UNDRAWN_KEY_CHANGES)]
end

"""The staves of PrIMuS in `folder` as published, from its index, `staves.tsv`, written the first time ([`primus_staves`](@ref))."""
function published_staves(folder::AbstractString)
	index = joinpath(folder, "staves.tsv")
	isfile(index) && return read_staves(index, folder)
	staves = find_staves(folder)
	partial = index * ".part"
	open(partial, "w") do io
		for s in staves
			println(io, s.id, '\t', relpath(s.image, folder), '\t', join(s.agnostic, ' '), '\t', join(s.semantic, ' '))
		end
	end
	mv(partial, index; force = true)
	staves
end

"""The staves of `folder`'s index, `staves.tsv` ([`primus_staves`](@ref)), their images' paths within `folder`."""
function read_staves(index::AbstractString, folder::AbstractString)
	staves = Stave[]
	for line in eachline(index)
		id, image, agnostic, semantic = split(line, '\t')
		push!(staves, Stave(id, joinpath(folder, image), String.(split(agnostic, ' '; keepempty = false)),
			String.(split(semantic, ' '; keepempty = false))))
	end
	staves
end

"""The staves of the folders below `folder`, each from its image and its files of the two encodings, in the order of their names."""
function find_staves(folder::AbstractString)
	staves = Stave[]
	for (root, _, files) in walkdir(folder)
		for file in files
			endswith(file, ".png") && !startswith(file, "._") || continue
			id = file[1:end - 4]
			agnostic, semantic = joinpath(root, id * ".agnostic"), joinpath(root, id * ".semantic")
			isfile(agnostic) && isfile(semantic) || continue
			push!(staves, Stave(id, joinpath(root, file), encoding_tokens(agnostic), encoding_tokens(semantic)))
		end
	end
	sort!(staves; by = s -> s.id)
end

"""
	stave_text(stave, encoding = :agnostic) -> String

The music of `stave` in `encoding`, `:agnostic` or `:semantic`, as the text of a line Seshat trains on: its tokens
separated by spaces, so that a model with the token separator `" "` (Seshat's `with_token_separator`) reads each token
as one label.
"""
function stave_text(stave::Stave, encoding::Symbol = :agnostic)
	encoding in (:agnostic, :semantic) || throw(ArgumentError("The encoding is :agnostic or :semantic, not $(repr(encoding))."))
	join(getfield(stave, encoding), ' ')
end

"""
	split_staves(staves; validation = 0.1, test = 0.1, seed = 1) -> (training, validation, test)

`staves` drawn at random, with the seed `seed`, into three sets: `validation` and `test`, shares of them, and the
others for training, each in the order of `staves`. The same staves and seed give the same sets, so that two models,
as one of each encoding, are trained and measured on the same staves.
"""
function split_staves(staves::AbstractVector{Stave}; validation::Real = 0.1, test::Real = 0.1, seed::Integer = 1)
	0 < validation < 1 && 0 <= test < 1 && validation + test < 1 ||
		throw(ArgumentError("validation (more than 0) and test (0 or more) are shares of the staves, less than 1 together."))
	n = length(staves)
	order = randperm(Xoshiro(seed), n)
	tested, validated = round(Int, test * n), max(1, round(Int, validation * n))
	n - tested - validated >= 1 || throw(ArgumentError("$(n) staves are too few to draw three sets from."))
	(training = staves[sort(order[tested + validated + 1:end])], validation = staves[sort(order[tested + 1:tested + validated])],
		test = staves[sort(order[1:tested])])
end

"""
	training_lines(model, staves; encoding = :agnostic, prepare = :by_batch) -> Vector{TrainingLine}

Each of `staves` as a line Seshat's `fine_tune` trains `model` on: its image, read and prepared as `model` reads a line
(Seshat's `line_image`: for a model of Kraken's, in grey, scaled to its height and padded), and its music in
`encoding` ([`stave_text`](@ref)), each from its image file, line 1. `prepare` says when the images are prepared:

- `:by_batch`, as training reaches each batch of lines, and let go after it (Seshat's `PendingImage`): the memory holds
  a batch's images, whatever the number of staves, and each image is read and prepared again at each epoch;
- `:at_once`, all of them now, on Julia's threads, and kept: no image is prepared twice, but they all stay in memory,
  about 9.4 GiB for the 70,135 training staves of PrIMuS at a height of 128 (in proportion
  to the square of the height). A stave whose image `model` cannot prepare is left out.

With `:by_batch` such a stave is left out when the training starts, which prepares every image once to check it.
"""
function training_lines(model, staves::AbstractVector{Stave}; encoding::Symbol = :agnostic, prepare::Symbol = :by_batch)
	prepare in (:by_batch, :at_once) || throw(ArgumentError("prepare is :by_batch or :at_once, not $(repr(prepare))."))
	if prepare === :by_batch
		return [TrainingLine(PendingImage(() -> line_image(model, read_image(stave.image))), stave_text(stave, encoding), stave.image, 1)
			for stave in staves]
	end
	lines = Vector{Union{Nothing, TrainingLine}}(undef, length(staves))
	Threads.@threads :dynamic for k in eachindex(staves)
		stave = staves[k]
		image = line_image(model, read_image(stave.image))
		lines[k] = image === nothing ? nothing : TrainingLine(image, stave_text(stave, encoding), stave.image, 1)
	end
	TrainingLine[line for line in lines if line !== nothing]
end

"""
	stave_model(staves; encoding = :agnostic, height = 128, rng = Random.default_rng()) -> LineRecogniser

A new recognition model in Kraken's format, with random weights, to train on `staves` in `encoding` ([`stave_text`](@ref)):
Kraken's default network (Seshat's `new_model`) reading lines `height` pixels high, a label for each token of the
staves, in sorted order, and a space between the tokens of a text (Seshat's `token_separator`). A lower height takes
less memory to train, in proportion to its square, at the cost of the detail of small symbols, such as dots,
accidentals and the numbers of a multi-bar rest. `rng` draws the weights.
"""
function stave_model(staves::AbstractVector{Stave}; encoding::Symbol = :agnostic, height::Integer = 128,
		rng::AbstractRNG = Random.default_rng())
	encoding in (:agnostic, :semantic) || throw(ArgumentError("The encoding is :agnostic or :semantic, not $(repr(encoding))."))
	height >= 16 || throw(ArgumentError("A line is at least 16 pixels high, not $(height)."))
	tokens = sort!(unique(t for stave in staves for t in getfield(stave, encoding)))
	vgsl = replace(Seshat.KRAKEN_RECOGNITION_SPEC, r"^\[1,120," => "[1,$(height),")
	new_model(LineRecogniser, tokens; vgsl, separator = " ", rng)
end
