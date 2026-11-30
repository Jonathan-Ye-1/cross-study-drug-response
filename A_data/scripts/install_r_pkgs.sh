#!/bin/bash
# macOS + Homebrew only: build R packages without Anaconda on PATH (its xml2-config/libxml2 breaks igraph linking).
# On Linux / Windows, just run: Rscript scripts/install_r_pkgs.R
export PATH="/opt/homebrew/opt/libxml2/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export PKG_CONFIG_PATH="/opt/homebrew/opt/libxml2/lib/pkgconfig:/opt/homebrew/lib/pkgconfig"
export LDFLAGS="-L/opt/homebrew/opt/libxml2/lib -L/opt/homebrew/lib"
export CPPFLAGS="-I/opt/homebrew/opt/libxml2/include -I/opt/homebrew/include"
Rscript "$(dirname "$0")/install_r_pkgs.R"
