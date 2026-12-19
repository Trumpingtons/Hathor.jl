# The fixed test sets of Hathor's benchmark, each pinned to a commit or a checksum, so that what is measured never
# changes: photographs of printed scores (set b) and photographs of manuscripts, by composers and copyists (set c).
# Shared by prepare.jl, which builds the data folder once, and the scripts that measure. Every
# page is one that none of the models compared was trained on: a test split, or photographs made for testing only.
# Nothing of the sets is redistributed here: prepare.jl fetches each from where it is published.

using Hathor, JSON, SHA, Downloads, DuckDB

const USER_AGENT = "Hathor.jl benchmark (https://github.com/Trumpingtons/Hathor.jl)"

"""
The folder of the prepared sets: `HATHOR_BENCHMARK_DATA`, or `benchmark` in Hathor's scratch space of the Julia depot,
beside its models, outside any folder a cloud drive keeps in step (the sets are about a thousand files).
"""
data_folder() = get(ENV, "HATHOR_BENCHMARK_DATA", joinpath(dirname(Hathor.models_folder()), "benchmark"))

"""
The Python that converts MusicXML to `**kern` with Verovio (its `musicxml-hum` input, Craig Sapp's musicxml2hum):
`HATHOR_VEROVIO_PYTHON`, or `python3`, with the package `verovio` installed.
"""
verovio_python() = get(ENV, "HATHOR_VEROVIO_PYTHON", "python3")

# --- (b) photographs of printed scores ----------------------------------------------------------------------------

"""
homr-photo-pages (github.com/slobaspeed/homr-photo-pages), its folder `photos/test`: 40 phone photographs of the
printed pages T43 to T50, made for testing only ("never train on these"), each read against the exact MusicXML of
its page in `templates/keys`; photographs and keys CC BY-NC-SA 4.0, as the ASAP scores they show.
"""
const PHOTOGRAPHS = (
	repository = "slobaspeed/homr-photo-pages",
	commit = "cdb998fae649a54d39fc5b751066559af5893706",
	licence = "CC BY-NC-SA 4.0",
	photos = [
		"T43__IMG_20261101_083726.jpg" => "5f1f23c50cec6070f3442fe82d40c64efaff89127869ce6ed1ed12cdd75aa460",
		"T43__IMG_20261101_083731.jpg" => "35bed6bdd0ac03148e58d897b91fcc30222adfdc7e936f83ec706b28d08707d6",
		"T43__IMG_20261101_083743.jpg" => "9452ed79051dce60402db2639da1981e34e77e2f367194a183f902fb08ccb85c",
		"T43__IMG_20261101_083746.jpg" => "9e11e5be680e4721131d86863712c01ed16a6ada4cdc61b19ec0f93278f8e0d8",
		"T43__IMG_20261101_083808.jpg" => "708901e030aecb721e70fcdc883112a0aceb4ebc741c3b24c37999f49576eb05",
		"T44__IMG_20261101_083837.jpg" => "8927e8b81e6169d69faa3822dff95887515b45e59d2577e931351851357c99a9",
		"T44__IMG_20261101_083856.jpg" => "d8c9fb097d6f833b053c0a7d169fe2ab89f354d97453d5116b71e8add02dd0ca",
		"T45__IMG_20261101_083925.jpg" => "13602688e2c3550f295d84698e56d7140095a30a2d491663ee74d4580e13fa3e",
		"T45__IMG_20261101_083934.jpg" => "faca9b7dc318c0ca52651a11374847e037227cd2d59981727ebed00cc75b1eb4",
		"T45__IMG_20261101_083946.jpg" => "ffe4a0d8b3a2429e5d1a37c07e8bb12aa423b6d088095537771628dbab9bcd19",
		"T45__IMG_20261101_083956.jpg" => "45c13154a1756fc2c05de620f16f90fa5b2254f968e6231748ecc28b2d9541ed",
		"T46__IMG_20261101_084020.jpg" => "c9ac0420f781015002e8e30e91f1f7263395b8662622b8c8e3380f187043747f",
		"T46__IMG_20261101_084032.jpg" => "ba1f7461a7c834eeeba9917eab087f0ad68a0eaa104eead3e708dee33999822e",
		"T46__IMG_20261101_084053.jpg" => "d6d86146d6d7dd4feeeef72f7343b4ee25fed56e3ac0b83cfb0cd42d947e522e",
		"T46__IMG_20261101_084056.jpg" => "1f9846ef7891e6c7e8422f219688943d5c79984b17a8693ed037fc16f6a38d48",
		"T46__IMG_20261101_084107.jpg" => "1d9e21de0c11ff72d02a232e340e2e36aa275012fb6a7be91d077ef31ff736c9",
		"T46__IMG_20261101_084126.jpg" => "db90e614b4173cb894ae0eeb44b0fae1019f529837a845e2ff34fdb90ea6e86d",
		"T47__IMG_20261101_084141.jpg" => "97ab1cd0d44827bc9f6c84327fe61b631a25fa61e971d6c7df00f859fa0a28b4",
		"T47__IMG_20261101_084148.jpg" => "288edd6ce4ed81cb98b4fb222472477e591f2f0113f901d40521636b76a26da1",
		"T47__IMG_20261101_084204.jpg" => "fb71eb635ee571dfe4f97c589829f7b4c259167d32391bc414c3c5c59d936844",
		"T47__IMG_20261101_084213.jpg" => "95a90cc0eb7999fdebe4eb386bfff6c4d28cdb8ec57af29c07bbc4079e958532",
		"T47__IMG_20261101_084224.jpg" => "1df6848e2b2f0947f9983f933afab63ca917b1bf31854bc8d7183b1065ab649b",
		"T48__IMG_20261101_084248.jpg" => "4cfecbbcb68def6ad887c3da747fc09d2e5b2992b1e8146f2bf911563102ddeb",
		"T48__IMG_20261101_084303.jpg" => "11edf5cf3d7deff753109d78116d44e4e713cb622eb8b3573b8160bb6f5c7596",
		"T48__IMG_20261101_084312.jpg" => "a40bc75068d2b9d18995235da0865cf406fecd36543441dab41ca087633232a8",
		"T48__IMG_20261101_084324.jpg" => "020e648c7fb7ebff9397febd50f35bbe60275aaec0b069679d14c5255ad7ccd5",
		"T48__IMG_20261101_084327.jpg" => "905f88cf52f2c74c8bace2d49fa512e5f3854480a2a61f0a7691d4810a114aec",
		"T48__IMG_20261101_084332.jpg" => "647a70660b869bad31dc0fd17c8c9edae452743fbc0106a9419b2c2ea44c6b7a",
		"T49__IMG_20261101_084401.jpg" => "fa635728a7b81a3ad2b4dc7a8fcc0674e24a3403c2b691e5221be39c232deec7",
		"T49__IMG_20261101_084419.jpg" => "f5209194e1d16b004f5417c6ca9c8b7de9991e2b9d9090cbea6f0effc2b53f30",
		"T49__IMG_20261101_084427.jpg" => "81c5297796f4eb041dcd053b6720870dfa598c6faa693818897a88ff9a64e5e6",
		"T49__IMG_20261101_084431.jpg" => "6feac60539fc05a313df6b97bea3f7d4e015bd97b638f6171b0023b9097a824a",
		"T49__IMG_20261101_084439.jpg" => "b82d5f6b41c0b58b6635cfc2d344852fb6749234f568e52edcbb0e850be3079f",
		"T49__IMG_20261101_084452.jpg" => "7884c7e5324cc6629a5c212372aa284fa9d33f72c02ef58f1ad323f2a3ccf9ee",
		"T50__IMG_20261101_084522.jpg" => "3f18e31872da88eaf3215006f684d0aa81f996b5f423c2924ca83ca9f3afa1f2",
		"T50__IMG_20261101_084533.jpg" => "27d2b086eb860ac0a3b891e058d604c3894fa840a1b3fdb9aa71ee2755e8a766",
		"T50__IMG_20261101_084538.jpg" => "e6e28aba5895f762bf1a3bf416bfaeb5e48ac98d2309bfc267f3fa0aca5fa22a",
		"T50__IMG_20261101_084550.jpg" => "eed365d1cc36efdea255bf65663981a986b489381d4a27df07393267e1834a45",
		"T50__IMG_20261101_084601.jpg" => "b69314fc4809a466758aeee6ca20000b0c06aae53a9c49bb4a0be38141333773",
		"T50__IMG_20261101_084605.jpg" => "8d94d7248ece974168b20ef76ddeb30d989db2470d9eb163130ced535f8d2f79",
	],
	keys = [
		"T43.musicxml" => "d2e172a5af29f614556c13c3ea5750ed2a4fdf45dff4b538d8ad237d0155b56e",
		"T44.musicxml" => "8053e9ea0a1501a1395f61b2a7dac5916e52503dc0647df3b95fac43cabc9cbe",
		"T45.musicxml" => "d136e6ec679e28bab2a95584af047e027fa7d78537d510a81a118ae969fdd5a6",
		"T46.musicxml" => "3df758c1371ce89647a6a8bb841df1ca87382700cd2b98773300dca92e0511ba",
		"T47.musicxml" => "d8cba53a63d417ba3164f5d30f83caa7ab75cbe74c210a2ffd826fcb075a6846",
		"T48.musicxml" => "148278bc6fad6da84e15638baeff792bbf386af768b6e90507858cee7f1048a9",
		"T49.musicxml" => "455674db2088e4134fcaa0d4d513292c0b0b33837a92c08dc80daef8410cf22d",
		"T50.musicxml" => "85c5afeadbf9a34494c60fccef59c1b86238d4a0d7974b655fe84ed1ca9efdcb",
	],)

# --- (c) photographs of manuscripts ---------------------------------------------------------------------------------

"""
JAZZMUS (huggingface.co/datasets/PRAIG/JAZZMUS), lead sheets copied by hand by students and professionals of Spanish
jazz schools and conservatoires: the 32 pages whose staves are the test split of JAZZMUS_staffLevel (its 228 staves,
every stave of these pages), by the ids of their annotations; each page's reference its `**kern` and its MusicXML as
the annotation gives them. CC BY-NC 4.0.
"""
const JAZZMUS = (
	dataset = "PRAIG/JAZZMUS",
	commit = "7a17be374df813f2ee155ed7a2b6f0c39439ba41",
	file = "data/train-00000-of-00001.parquet",
	sha256 = "332582359283d8a50f1228f8c53f5cc0a24a1a40d2045828e75c978543612eff",
	# the test split of PRAIG/JAZZMUS_staffLevel at 912593a (data/test-00000-of-00001.parquet, SHA-256 020442682abc...),
	# whose stave images are named <piece>_<system id>, the ids of the systems of these pages
	pages = [22836, 23757, 171082, 22811, 23802, 170992, 23760, 170990, 22804, 170995, 170982, 22840, 22794, 23745, 171002,
		22807, 22838, 23788, 171003, 23753, 23766, 23773, 171023, 23742, 12017, 171010, 170986, 171007, 171067, 23797, 171039,
		22822],
	licence = "CC BY-NC 4.0",
)

"""
MusiCorpus 1.0 (Torras et al., 2026; hdl.handle.net/20.500.12800/1-6147, LINDAT/CLARIAH-CZ), one archive of 15.1 GB
of which only the pages wanted are read, by ranges of its bytes: the handwritten pages of the test splits of its two
datasets, CVC.Dolores (299, copies and autographs of the archives of Catalonia) and UFAL.OmniOMR (16 of its 20; the
other 4 are printed), each with its MusicXML transcription. CC BY-NC-SA 4.0.
"""
const MUSICORPUS = (
	address = "https://lindat.mff.cuni.cz/repository/server/api/core/bitstreams/fdf9ba56-1854-45fc-a8d2-311dfb3ad8c3/content",
	size = 15096020798,
	root = "musicorpus_v1.0",
	datasets = ["CVC.Dolores" => "c8fbbd7f2eff3c4bb53381b155bded83f3d7ba88b2b218d88543fbcf3531ada6",
		"UFAL.OmniOMR" => "c910a78b87901c0e7283fc89e04c4d9b5137d497067fb47d1d77e5cf5632cee1"],
	pages = 315,
	licence = "CC BY-NC-SA 4.0",
)
