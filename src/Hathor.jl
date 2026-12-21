"""
	Hathor

Optical music recognition in Julia: from the image of a score to its notes, built on Seshat.jl, whose image reading,
networks, training and error rates it uses through Seshat's exported interface. Its first data: PrIMuS, printed
incipits of one stave each, in the agnostic and semantic encodings of Calvo-Zaragoza and Rizo (2018).
"""
module Hathor

using Seshat
using Seshat: TrainingLine, PendingImage, line_image, read_lines
using CodecZlib, Downloads, Random, Tar
import EzXML, MIDI
import JSON, LinearAlgebra, NNlib, SHA, SpecialFunctions, TOML, XML2_jll
using Statistics: mean, median, std

export Stave, PRIMUS_ADDRESS, download_primus, primus_staves, stave_text, split_staves, training_lines, stave_model
export semantic_tokens, train_stave_model, stave_error_rates
export SMTModel, SMT_MODELS, download_smt, load_smt, read_score, read_lead_sheet
export YOLODetector, YOLOBox, load_yolo, detect_regions
export TranscodaModel, TRANSCODA_MODELS, download_transcoda, load_transcoda
export ZeusModel, ZEUS_MODELS, download_zeus, load_zeus, read_system, lmx_music_xml
export TorchvisionResNet, TorchvisionDenseNet, TorchvisionGoogLeNet
export RicordiClassifier, RICORDI_MODELS, RICORDI_CLASSES, download_ricordi, load_ricordi, classify_blob, RicordiBlob, ricordi_blobs
export StaffLineRemover, download_staff_lines, load_staff_lines, remove_staff_lines
export ONNXNetwork, download_music_xml_schema, validate_music_xml, music_xml_timeline, music_xml_midi, music_xml_kern
export MEI_EVENTS, mei_timeline, download_mei_schema, validate_mei
export kern_document, engrave, kern_mei
export HOMR_MODELS, download_homr, HomrTransformer, HomrSymbol, load_homr_transformer, read_stave
export HOMR_CLASSES, HomrSegnet, load_homr_segnet, segment_page, HomrPage, homr_page, HomrBox, HomrNotehead, HomrSymbols, homr_symbols, HomrStave, HomrStavePoint, homr_staves
export HomrNote, HomrBarLine, homr_place_symbols!, HomrRelations, load_homr_relations, HomrSystem, homr_systems, homr_repair_systems
export HomrStaveImage, homr_stave_image, homr_stave_images, HomrStaveMapping, homr_to_page
export HomrToken, HomrDuration, homr_duration, load_homr_numbers, homr_read_numbers
export HomrStaveReading, homr_read_stave, homr_read_staves, homr_to_photo
export homr_voices, homr_remove_duplicated_symbols, homr_restore_triplets
export homr_music_xml, write_homr_music_xml, homr_last_time_signatures, homr_parts_with_lower_staff
export PageStave, PageNote, NotedPage, NoteReader, read_notes, music_xml_page_notes, monotone_match, place_on_heads, HomrNoteReader
export TextBand, LineFinder, find_text_lines, StaveBandFinder, ReadBand, character_columns, read_bands
export Syllable, LyricState, LyricRules, LYRIC_STEPS, cut_syllables!, keep_lyric_lines!, assign_staves!, number_verses!, tie_syllables!, split_words!, hyphenate, apply_lyric_rules
export LyricsReading, read_lyrics, lyrics_music_xml, write_lyrics_music_xml

include("primus.jl")
include("semantic.jl")
include("base_models.jl")
include("smt.jl")
include("zip.jl")
include("onnx_tensors.jl")
include("onnx_network.jl")
include("music_xml_schema.jl")
include("music_xml_timeline.jl")
include("music_xml_midi.jl")
include("music_xml_kern.jl")
include("mei.jl")
include("engrave.jl")
include("opencv.jl")
include("geometry.jl")

# Ultralytics YOLO, ported: AGPL-3.0 (src/yolo.jl)
include("yolo.jl")
include("lead_sheet.jl")
include("zeus.jl")
include("lmx.jl")
include("torchvision.jl")
include("blobs.jl")

# The staff-line removal of Gallego and Calvo-Zaragoza, ported: GPL-3.0 (src/staff_lines/staff_lines.jl)
include("staff_lines/staff_lines.jl")
include("ricordi.jl")

# Transcoda, ported: AGPL-3.0 (src/transcoda/transcoda.jl)
include("transcoda/transcoda.jl")

# homr, ported: AGPL-3.0 with the homr app permission (src/homr/models.jl)
include("homr/models.jl")
include("homr/vocabulary.jl")
include("homr/transformer.jl")
include("homr/segnet.jl")
include("homr/page.jl")
include("homr/shapes.jl")
include("homr/staves.jl")
include("homr/systems.jl")
include("homr/stave_images.jl")
include("homr/numbers.jl")
include("homr/reading.jl")
include("homr/voices.jl")
include("homr/triplets.jl")
include("homr/music_xml_model.jl")
include("homr/music_xml_builder.jl")
include("homr/music_xml_passes.jl")
include("homr/music_xml_writer.jl")

# The lyric step: Hathor's own, MIT; it only calls the port of homr (src/lyrics)
include("lyrics/notes.jl")
include("lyrics/lines.jl")
include("lyrics/rules.jl")
include("lyrics/lyrics.jl")

end
