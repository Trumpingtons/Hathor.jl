# The base models of PrIMuS, one for each encoding, trained on the same staves and measured on the same held-out
# staves, in their own encoding and in the semantic one: the comparison of the encodings (step 3 of the plan).

"""
	train_stave_model(sets, folder; encoding = :agnostic, height = 128, seed = 1, kwargs...) -> (model, report)

A new model ([`stave_model`](@ref)) trained on the staves `sets.training` in `encoding` and validated on
`sets.validation`, as [`split_staves`](@ref) gives them, by Seshat's `fine_tune` with Kraken's defaults: AdamW at a
learning rate of 0.001, batches of as many staves as the computer has cores, until the symbol accuracy on the validation
staves has not improved for 10 epochs. The images are prepared batch by batch ([`training_lines`](@ref)).

The progress is kept in `folder` (Seshat's `training_progress`): `progress.json` after each epoch, with each epoch's
loss, error rates and seconds, and the model of the best epoch so far, `best.safetensors`, so that a training stopped
keeps it; at the end, the model of the best epoch as `model.safetensors`. `seed` draws the weights and the order of the
staves; `kwargs` go to `fine_tune` (`epochs = 2`, say).
"""
function train_stave_model(sets, folder::AbstractString; encoding::Symbol = :agnostic, height::Integer = 128,
		seed::Integer = 1, kwargs...)
	rng = Xoshiro(seed)
	model = stave_model(sets.training; encoding, height, rng)
	train, valid = training_lines(model, sets.training; encoding), training_lines(model, sets.validation; encoding)
	progress = training_progress(folder)
	tuned, report = try
		fine_tune(model, train; validation = valid, rng, on_epoch = progress, label = "primus-$(encoding)", kwargs...)
	catch e
		progress(nothing, nothing; state = "failed", message = sprint(showerror, e))
		rethrow()
	end
	save_model(joinpath(folder, "model.safetensors"), tuned)
	progress(report, nothing; state = "finished")
	tuned, report
end

"""
	stave_error_rates(model, staves; encoding = :agnostic, batch_size = Sys.CPU_THREADS) -> NamedTuple

The symbol error rates of `model`, trained in `encoding`, on `staves`: the symbols to insert, delete or replace to turn
what it reads on each stave into the stave's transcription, summed over the staves, over the symbols of the
transcriptions. In the model's own encoding (`ser`), and in the semantic encoding (`semantic_ser`), in which the two
encodings are compared: what an agnostic model reads is turned into semantic symbols by Hathor's rules
([`semantic_tokens`](@ref)) first. With the symbols and errors behind each rate, the staves, and those whose symbols
the rules could not turn (`unturned`), counted as read empty.
"""
function stave_error_rates(model, staves::AbstractVector{Stave}; encoding::Symbol = :agnostic, batch_size::Integer = Sys.CPU_THREADS)
	texts = read_lines(model, training_lines(model, staves; encoding), batch_size)
	read = [String.(split(text, ' '; keepempty = false)) for text in texts]
	unturned = 0
	semantic = encoding === :semantic ? read : map(read) do tokens
		try
			semantic_tokens(tokens)
		catch
			unturned += 1
			String[]
		end
	end
	errors(found, encoding) = sum(error_rates(join(f, ' '), stave_text(stave, encoding); separator = " ").token_errors
		for (f, stave) in zip(found, staves))
	symbols(encoding) = sum(length(getfield(stave, encoding)) for stave in staves)
	own, semantic_errors = errors(read, encoding), errors(semantic, :semantic)
	(ser = own / symbols(encoding), semantic_ser = semantic_errors / symbols(:semantic), symbols = symbols(encoding),
		errors = own, semantic_symbols = symbols(:semantic), semantic_errors, staves = length(staves), unturned)
end
