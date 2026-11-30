options(repos = c(CRAN = "https://cloud.r-project.org"), Ncpus = 8)
if (!requireNamespace("BiocManager", quietly = TRUE)) install.packages("BiocManager")
BiocManager::install(c("PharmacoGx", "SummarizedExperiment"), ask = FALSE, update = FALSE)
cat("PharmacoGx", as.character(packageVersion("PharmacoGx")), "\n")
