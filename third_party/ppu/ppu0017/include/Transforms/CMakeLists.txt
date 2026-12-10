set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name PPU0017Transforms)
add_public_tablegen_target(PPU0017TransformsIncGen)
