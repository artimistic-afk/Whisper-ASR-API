import whisper

model = whisper.load_model("base", device="cpu")

print(type(model))                     # the class
print(model.device)                    # where it runs
print(model.is_multilingual)           # can it do many languages?
print(model.dims)                      # its sizes (layers, width...)
print(sum(p.numel() for p in model.parameters()))  # how many parameters