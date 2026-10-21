/* the .npullm model linked into the bare-metal image; MODEL is the file path (from the Makefile) */
  .section .rodata.npullm, "a"
  .balign 64
  .global npullm_blob_start, npullm_blob_end
npullm_blob_start:
  .incbin MODEL
npullm_blob_end:
