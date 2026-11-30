# Inspect the structure of a PharmacoSet's treatment response (old list-style or new TreatmentResponseExperiment).
suppressPackageStartupMessages(library(PharmacoGx))
f <- commandArgs(trailingOnly = TRUE)[1]
p <- readRDS(f)
tr <- treatmentResponse(p)
cat("treatmentResponse class:", class(tr), "\n")
if (is(tr, "TreatmentResponseExperiment")) {
  cat("assayNames:", paste(assayNames(tr), collapse = ", "), "\n")
  cat("rowData cols:", paste(colnames(rowData(tr)), collapse = ", "), "\n")
  cat("colData cols:", paste(head(colnames(colData(tr)), 30), collapse = ", "), "\n")
  print(head(rowData(tr), 3)); print(head(colData(tr)[, 1:min(4, ncol(colData(tr)))], 3))
  for (a in assayNames(tr)) {
    x <- assay(tr, a, withDimnames = TRUE, summarize = FALSE)
    cat("\n== assay", a, ":", nrow(x), "rows; cols:", paste(colnames(x), collapse = ", "), "\n")
    print(head(as.data.frame(x), 3))
  }
} else {
  cat("names:", paste(names(tr), collapse = ", "), "\n")
  info <- tr$info; cat("info cols:", paste(colnames(info), collapse = ", "), "\n")
  print(head(info[, 1:min(8, ncol(info))], 3))
  cat("profiles cols:", paste(colnames(tr$profiles), collapse = ", "), "\n")
  print(head(tr$profiles, 3))
}
ti <- treatmentInfo(p); cat("\ntreatmentInfo:", nrow(ti), "cols:", paste(colnames(ti), collapse = ", "), "\n")
ci <- sampleInfo(p); cat("sampleInfo:", nrow(ci), "cols:", paste(head(colnames(ci), 40), collapse = ", "), "\n")
cat("molecular profiles:", paste(mDataNames(p), collapse = ", "), "\n")
