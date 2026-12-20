# The fixed test sets of Hathor's benchmark, each pinned to a commit or a checksum, so that what is measured never
# changes: clean pages engraved by computer (set a), photographs of printed scores (set b) and photographs of
# manuscripts, by composers and copyists (set c).
# Shared by prepare.jl, which builds the data folder once, and the scripts that measure. Every
# page is one that none of the models compared was trained on: a test split, or photographs made for testing only.
# Nothing of the sets is redistributed here: prepare.jl fetches each from where it is published.

using Hathor, JSON, SHA, Downloads, DuckDB, Poppler_jll

const USER_AGENT = "Hathor.jl benchmark (https://github.com/Trumpingtons/Hathor.jl)"

"""
The folder of the prepared sets: `HATHOR_BENCHMARK_DATA`, or `benchmark` in Hathor's scratch space of the Julia depot,
beside its models, outside any folder a cloud drive keeps in step (the sets are about a thousand files).
"""
data_folder() = get(ENV, "HATHOR_BENCHMARK_DATA", joinpath(dirname(Hathor.models_folder()), "benchmark"))

# --- (a) clean pages engraved by computer ----------------------------------------------------------------------

"""
Famous pieces anyone can check by ear, each a page of the score the Mutopia Project (mutopiaproject.org) engraved with
LilyPond from its source, which is published beside it with a MIDI file of the same notes; a set to be enlarged with
time. `pdf` is the file as published (an A4 PDF, or a ZIP of PDFs holding `page_pdf`), `page` the page tested, `source`
the LilyPond source (a file, or a ZIP of files), `midi` the MIDI file or a ZIP of them; each with its SHA-256.
"""
const ENGRAVED = (
	site = "https://www.mutopiaproject.org/ftp",
	pieces = [
		(name = "KV331_3_RondoAllaTurca", title = "Mozart, Rondo alla turca, from the Sonata K. 331", scoring = "piano", folder = "MozartWA/KV331/KV331_3_RondoAllaTurca",
			pdf = "KV331_3_RondoAllaTurca-a4.pdf" => "605b2f3f18f50f202fb80efadada57548757b19fc7d9529ef9cd55a591a16259", page_pdf = "KV331_3_RondoAllaTurca-a4.pdf", page = 1,
			source = "KV331_3_RondoAllaTurca-lys.zip" => "ac2eba084c584b5e820e8a4554efdf630fa63e661b61ad064a85c041ce92fb24", midi = "KV331_3_RondoAllaTurca.mid" => "c14299cbdd34c8b2081da84dc06519ef8a52a0d589ee53c758d28b8e3d727d1c", licence = "Public Domain"),
		(name = "fur_Elise_WoO59", title = "Beethoven, Für Elise, WoO 59", scoring = "piano", folder = "BeethovenLv/WoO59/fur_Elise_WoO59",
			pdf = "fur_Elise_WoO59-a4.pdf" => "0641395b4e97811bb89751352719bb9994cacd4f13da7b9429fe65716dfdc328", page_pdf = "fur_Elise_WoO59-a4.pdf", page = 1,
			source = "fur_Elise_WoO59.ly" => "828a7bd1b42e441fe1b0eb0389ba46f1502dab28bbe488389e635fb446ba7a67", midi = "fur_Elise_WoO59.mid" => "1c12c21c7bbf4cf163896732672648a69d497636059837abd153c71abe50215a", licence = "Public Domain"),
		(name = "chopin_nocturne_op9_n2", title = "Chopin, Nocturne op. 9 no. 2", scoring = "piano", folder = "ChopinFF/O9/chopin_nocturne_op9_n2",
			pdf = "chopin_nocturne_op9_n2-a4.pdf" => "049a434aa4c5b5c7b837001cbc02245c220c429fed27728df98b0860c05f6438", page_pdf = "chopin_nocturne_op9_n2-a4.pdf", page = 1,
			source = "chopin_nocturne_op9_n2.ly" => "f35863a752f5b2805cd50272909b06bb8b1b1a8412d2b549fd13969a4481ab65", midi = "chopin_nocturne_op9_n2.mid" => "e202d3941ce5f26397f57f59f0e2e4e3ad9e19061fa3c4dc596c5ee6a6a2548e", licence = "CC BY-SA 3.0"),
		(name = "debussy_Ste_Bergamesq_Clair", title = "Debussy, Clair de lune, from the Suite bergamasque", scoring = "piano", folder = "DebussyC/L75/debussy_Ste_Bergamesq_Clair",
			pdf = "debussy_Ste_Bergamesq_Clair-a4.pdf" => "6f8ab460228af0f86663c9eba64e508e1af408bb635dcd593a037241d19b6cc3", page_pdf = "debussy_Ste_Bergamesq_Clair-a4.pdf", page = 1,
			source = "debussy_Ste_Bergamesq_Clair.ly" => "c1c58f806a8939fc5a157707ea479403abb9655a4820b25bb6b98e39fd781e7a", midi = "debussy_Ste_Bergamesq_Clair.mid" => "4eee9a1546ffde1ff74cb9824ba0e57cbc821185a15185bfea9faed97820bf8c", licence = "Public Domain"),
		(name = "bwv1007", title = "Bach, Cello Suite no. 1, Prélude, BWV 1007", scoring = "cello solo", folder = "BachJS/BWV1007/bwv1007",
			pdf = "bwv1007-a4-pdfs.zip" => "97b91d9f4d0db9c4cb7be62d853183e389c44f351991da8c62b73c7a769dccaa", page_pdf = "bwv1007-a4.pdf", page = 1,
			source = "bwv1007-lys.zip" => "b3497b85f8351fb8812577c7faf49c157ef37876eadc71d76214f92ef10ccf6e", midi = "bwv1007-mids.zip" => "57fccefc88f315d90e479ce400a6647fc86fbc2b5cbda64f5f29e6c58ea143ce", licence = "Public Domain"),
		(name = "bach-air", title = "Bach, Air, from the Orchestral Suite no. 3, BWV 1068", scoring = "strings", folder = "BachJS/BWV1068/bach-air",
			pdf = "bach-air-a4-pdfs.zip" => "3e5ed71e99e8f4a18054e51d95d4d2b90ee4cb842e867da75d4502c7d75d2628", page_pdf = "bach-air-score-a4.pdf", page = 1,
			source = "bach-air-lys.zip" => "e54bfbf7c15cc1e101b3d4359ac8da2af728c7b38323fb083f93b0e3cb299388", midi = "bach-air-mids.zip" => "af2a0b1c1649cf212f7d358d48f0a591a48c4ac907aaa26773c422d039860bf2", licence = "CC BY-SA 3.0"),
		(name = "eine-kleine-nachtmusik-mvt1", title = "Mozart, Eine kleine Nachtmusik, K. 525, first movement", scoring = "strings", folder = "MozartWA/KV525/eine-kleine-nachtmusik-mvt1",
			pdf = "eine-kleine-nachtmusik-mvt1-a4-pdfs.zip" => "70c9855d070abf8cf5b99f02ff0ec155284772e01c9cc97fb373f07ce41427d9", page_pdf = "eine-kleine-nachtmusik-mvt1-a4.pdf", page = 1,
			source = "eine-kleine-nachtmusik-mvt1-lys.zip" => "08ddcef196c3b7e28e3cd3fbca3df980c3bcb373b47d41fb69571faaa98d76dd", midi = "eine-kleine-nachtmusik-mvt1.mid" => "f8b6dc991df6e90e2e2e11d561ab2cf8fec47beda747c69984c3fef4b539506b", licence = "Public Domain"),
		(name = "op76-n3", title = "Haydn, String Quartet op. 76 no. 3, Emperor, Poco adagio cantabile", scoring = "string quartet", folder = "HaydnFJ/O76/op76-n3",
			pdf = "op76-n3-a4-pdfs.zip" => "1d20b499e4a3ffd89f4111638febace9b04a6a23bc088fbcbb6b14e5ae2a0709", page_pdf = "score-a4.pdf", page = 7,
			source = "op76-n3-lys.zip" => "9cfc24290db4e822e324df4a0d39a3e71d95dfdef2afc3ff1cf59e91cbd1d684", midi = "op76-n3-mids.zip" => "ebd11b1e4573d91abcabc458284b683799c2e8d3619f81d7b19ad9abff988dca", licence = "Public Domain"),
		(name = "forelle", title = "Schubert, Die Forelle, D 550", scoring = "voice and piano", folder = "SchubertF/D550/forelle",
			pdf = "forelle-a4.pdf" => "861ca3eb8a4fb5283a54376738a3ba68fb42b6a1e65c00c727aae972d7f36249", page_pdf = "forelle-a4.pdf", page = 1,
			source = "forelle-lys.zip" => "5a32e00b10fba47d4e48e359439ae758991246deb21ae2a867f7a728f06b5bb2", midi = "forelle.mid" => "3b6726f0ff6beaef51288a6a45f091f12a410adca6bc60e100de5ef62958e124", licence = "Public Domain"),
		(name = "Erlkoenig", title = "Schubert, Erlkönig, D 328", scoring = "voice and piano", folder = "SchubertF/D328/Erlkoenig",
			pdf = "Erlkoenig-a4.pdf" => "dfd76c0ddb804d0587048c61e4edec8dcd7a75b6e39e27420087ed510d89046b", page_pdf = "Erlkoenig-a4.pdf", page = 1,
			source = "Erlkoenig.ly" => "1d1c7f58333446c7fcf9a2fd9d9a7f1ae794ca805990253d0933d2bb0b4f50af", midi = "Erlkoenig.mid" => "e433eca07d4d1ca85622bfc0fafeb6f74ac84710f1eebe57a1e1199876fc6603", licence = "Public Domain"),
		(name = "magicflute-14-aria", title = "Mozart, Die Zauberflöte, No. 14, Der Hölle Rache", scoring = "opera, full score", folder = "MozartWA/KV620/magicflute-14-aria",
			pdf = "magicflute-14-aria-a4-pdfs.zip" => "423f1c1d4bbab27cff6296c614e14147bb866b9fa6977244a24784e1eeb29eea", page_pdf = "MF14-ArieScore-a4.pdf", page = 1,
			source = "magicflute-14-aria-lys.zip" => "15139b664af4f14fdcad3b4a39fd21752ea519b9949bf562787fa2d8068f2347", midi = "magicflute-14-aria-mids.zip" => "f27fc1dc545f7862f5cb03907a661c9faea585d327856c3e915053f84cba1ae9", licence = "Public Domain"),
		(name = "Traviata_02", title = "Verdi, La traviata, No. 2, Brindisi (Libiamo)", scoring = "opera, vocal score", folder = "VerdiG/Traviata_02",
			pdf = "Traviata_02-a4.pdf" => "cfc4a9bce66801b84d72ac2c02ca4eb2a9cc158f8d0ebb1a519e117e6e7a289a", page_pdf = "Traviata_02-a4.pdf", page = 1,
			source = "Traviata_02.ly" => "e53bd3d383a5379d37c41387051cc7f50b89f0050ff8a8cf25cf6b1f4b5993f4", midi = "Traviata_02.mid" => "b6d7d5243e9543e7d43cfb427ed7f2fb567165b7d4037734295cf44cb12bc4b2", licence = "Public Domain"),
		(name = "hallelujah", title = "Handel, Messiah, Hallelujah, HWV 56", scoring = "choir and piano", folder = "HandelGF/hallelujah",
			pdf = "hallelujah-a4-pdfs.zip" => "2513be7ba654e7f9df532621cd710d6e7b23cc20395ee9ac97f412652018aad1", page_pdf = "chorale-score-a4.pdf", page = 1,
			source = "hallelujah-lys.zip" => "bece0f8dc876fbddd006d177a66f243b7813d4074bed9f276b03d10b665730ab", midi = "hallelujah-mids.zip" => "74bf4f72e3c534d3cea991885106a829c0bb38e362f13432e24b85a7981277d3", licence = "Public Domain"),
		(name = "ode", title = "Beethoven, Ode to Joy, arranged as a hymn for choir", scoring = "choir", folder = "BeethovenLv/ode",
			pdf = "ode-a4.pdf" => "b11e9f934de259ad3b9231e03000e8676cc5e5b85ea917cb387de06a10fe7864", page_pdf = "ode-a4.pdf", page = 1,
			source = "ode.ly" => "a0c865aa9f71221605362622d281405071e0734540e86ce131131757cc803a71", midi = "ode.mid" => "fb1604c08c865b275b464d74e5a7c526ff1a8acccdf9853cb92f0778daaed14b", licence = "Public Domain")
	],
)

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
