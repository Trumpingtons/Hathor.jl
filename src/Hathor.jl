"""
	Hathor

Optical music recognition in Julia: from the image of a score to its notes, built on Seshat.jl, whose image reading,
networks, training and error rates it uses through Seshat's exported interface. Its first data: PrIMuS, printed
incipits of one stave each, in the agnostic and semantic encodings of Calvo-Zaragoza and Rizo (2018).
"""
module Hathor

using Seshat
using Seshat: TrainingLine, PendingImage, line_image
using CodecZlib, Downloads, Random, Tar

export Stave, PRIMUS_ADDRESS, download_primus, primus_staves, stave_text, split_staves, training_lines, stave_model
export semantic_tokens

include("primus.jl")
include("semantic.jl")

end
