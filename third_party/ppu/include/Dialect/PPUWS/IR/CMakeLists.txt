set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})

set(LLVM_TARGET_DEFINITIONS PPUWSOps.td)
mlir_tablegen(Dialect.h.inc -gen-dialect-decls -dialect=ppuws)
mlir_tablegen(Dialect.cpp.inc -gen-dialect-defs -dialect=ppuws)
mlir_tablegen(Ops.h.inc -gen-op-decls)
mlir_tablegen(Ops.cpp.inc -gen-op-defs)
mlir_tablegen(Types.h.inc -gen-typedef-decls -typedefs-dialect=ppuws)
mlir_tablegen(Types.cpp.inc -gen-typedef-defs -typedefs-dialect=ppuws)
add_mlir_doc(PPUWSDialect PPUWSDialect dialects/ -gen-dialect-doc -dialect=ppuws)
add_mlir_doc(PPUWSOps PPUWSOps dialects/ -gen-op-doc -dialect=ppuws)
add_public_tablegen_target(PPUWSTableGen)

set(LLVM_TARGET_DEFINITIONS PPUWSAttrDefs.td)
mlir_tablegen(PPUWSAttrDefs.h.inc -gen-attrdef-decls)
mlir_tablegen(PPUWSAttrDefs.cpp.inc -gen-attrdef-defs)
mlir_tablegen(PPUWSAttrEnums.h.inc -gen-enum-decls)
mlir_tablegen(PPUWSAttrEnums.cpp.inc -gen-enum-defs)

set(LLVM_TARGET_DEFINITIONS PPUWSOpInterfaces.td)
mlir_tablegen(PPUWSOpInterfaces.h.inc -gen-op-interface-decls)
mlir_tablegen(PPUWSOpInterfaces.cpp.inc -gen-op-interface-defs)

add_public_tablegen_target(PPUWSAttrDefsIncGen)
