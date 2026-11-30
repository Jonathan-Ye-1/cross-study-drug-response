# Export a PharmacoSet (.rds from Zenodo 21990477) to three CSV tables.
# Handles both the old list-style treatmentResponse (PRISM) and the new TreatmentResponseExperiment (CTRPv2.1, NCI60-2026).
# Usage: Rscript export_pset.R <pset.rds> <out_prefix>
#   <out_prefix>_response.csv : sampleid, treatmentid, recomputed AAC / IC50 / AUC (+ GI50 for NCI-60), dose range
#   <out_prefix>_drugs.csv    : treatmentInfo as provided (name, SMILES, InChIKey, ... when present)
#   <out_prefix>_cells.csv    : sampleInfo as provided (tissue, DepMap / Cellosaurus IDs, ... when present)
suppressPackageStartupMessages({ library(PharmacoGx); library(data.table) })
args <- commandArgs(trailingOnly = TRUE); f <- args[1]; out <- args[2]
t0 <- Sys.time(); p <- readRDS(f)
# old PSets (e.g. PRISM) still carry @sensitivity / @drug / @cell even though the class now names them differently
has <- function(s) !is.null(attr(p, s, exact = TRUE))
old <- has("sensitivity")
cat("file:", f, "| name:", name(p), "\n")

KEEP <- c("aac_recomputed", "ic50_recomputed", "auc_recomputed", "EC50_recomputed", "EC50", "HS", "E_inf", "Rsq",
          "GI50", "TGI", "LC50", "dose_min_umol", "dose_max_umol", "dose_min_logM", "dose_max_logM",
          "n_fit_points", "recomputed_fit_status", "auc_published", "ic50_published", "published_auc",
          "CONCENTRATION_UNIT", "LOG_HI_CONCENTRATION")
tr <- if (old) NULL else treatmentResponse(p)
if (!is.null(tr) && is(tr, "TreatmentResponseExperiment")) {
  x <- as.data.table(assay(tr, "profiles", withDimnames = TRUE, summarize = FALSE))
  # CTRPv2.1 uses master_ccl_id / master_cpd_id; map them to the PSet's sampleid / treatmentid via colData / rowData
  if (!"sampleid" %in% names(x) && "master_ccl_id" %in% names(x)) {
    cd <- as.data.table(colData(tr)); print(head(cd, 2))
    sc <- intersect(c("sampleid", "sample_uid"), names(cd))
    if (length(sc)) x <- merge(x, unique(cd[, c("master_ccl_id", sc[1]), with = FALSE]), by = "master_ccl_id", all.x = TRUE)
    if (!"sampleid" %in% names(x)) x[, sampleid := as.character(master_ccl_id)]
  }
  if (!"treatmentid" %in% names(x)) {
    tc <- intersect(c("Compound.Name", "master_cpd_id"), names(x))[1]; x[, treatmentid := get(tc)]
  }
} else {
  sens <- if (old) attr(p, "sensitivity") else tr
  info <- as.data.table(sens$info, keep.rownames = "exp_id"); prof <- as.data.table(sens$profiles, keep.rownames = "exp_id")
  setnames(info, c("cellid", "drugid"), c("sampleid", "treatmentid"), skip_absent = TRUE)
  x <- merge(info[, .(exp_id, sampleid, treatmentid)], prof, by = "exp_id")
  # old PSets keep doses in sens$raw [experiment x dose x (Dose, Viability)]; take the tested range per experiment (uM)
  raw <- sens$raw
  if (!is.null(raw) && length(dim(raw)) == 3) {
    dz <- suppressWarnings(matrix(as.numeric(raw[, , 1]), nrow = dim(raw)[1]))
    rng <- data.table(exp_id = dimnames(raw)[[1]],
                      dose_min_umol = suppressWarnings(apply(dz, 1, min, na.rm = TRUE)),
                      dose_max_umol = suppressWarnings(apply(dz, 1, max, na.rm = TRUE)))
    rng[!is.finite(dose_min_umol), dose_min_umol := NA][!is.finite(dose_max_umol), dose_max_umol := NA]
    x <- merge(x, rng, by = "exp_id", all.x = TRUE)
  }
}
id_cols <- intersect(c("sampleid", "treatmentid", "master_ccl_id", "master_cpd_id", "Broad.Compound.ID", "NSC"), names(x))
x <- x[, c(id_cols, intersect(KEEP, names(x))), with = FALSE]
fwrite(x, paste0(out, "_response.csv"))
cat("response rows:", nrow(x), "| samples:", uniqueN(x$sampleid), "| treatments:", uniqueN(x$treatmentid), "\n")
for (c in intersect(KEEP, names(x))) {
  v <- suppressWarnings(as.numeric(x[[c]])); if (all(is.na(v))) { cat(sprintf("  %-24s (non-numeric) e.g. %s\n", c, paste(head(unique(x[[c]]), 3), collapse = " / "))); next }
  cat(sprintf("  %-24s finite %9d (%5.1f%%)  min %.3g  median %.3g  max %.3g\n", c, sum(is.finite(v)), 100 * mean(is.finite(v)),
              min(v[is.finite(v)]), median(v[is.finite(v)]), max(v[is.finite(v)])))
}
ti <- as.data.table(if (old) attr(p, "drug") else treatmentInfo(p), keep.rownames = "treatmentid_rn"); fwrite(ti, paste0(out, "_drugs.csv"))
ci <- as.data.table(if (old) attr(p, "cell") else sampleInfo(p), keep.rownames = "sampleid_rn")
ci <- ci[, !grepl("^Cellosaurus\\.(date|hla|sequence|genome|microsat|anecdotal|caution|misspelling|registration|omics|hierarchy|part|population|virology|biotech|group|discontinued)", names(ci)), with = FALSE]
fwrite(ci, paste0(out, "_cells.csv"))
cat("treatmentInfo:", nrow(ti), "rows; cols:", paste(names(ti), collapse = ", "), "\n")
cat("sampleInfo:", nrow(ci), "rows; cols:", paste(head(names(ci), 25), collapse = ", "), "\n")
cat("molecular profiles:", paste(names(attr(p, "molecularProfiles")), collapse = ", "), "| elapsed:", format(Sys.time() - t0), "\n")
