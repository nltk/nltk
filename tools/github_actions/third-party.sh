#!/usr/bin/env bash
# This install script is used in our GitHub Actions CI.
# See .github/workflows/ci.yml

verify_sha256() {
    local expected="$1" file="$2" actual
    if command -v sha256sum >/dev/null 2>&1; then
        actual=$(sha256sum "$file" | cut -d' ' -f1)
    else
        actual=$(shasum -a 256 "$file" | cut -d' ' -f1)
    fi
    [[ "$actual" == "$expected" ]] || {
        echo "SHA-256 mismatch for $file: expected $expected, got $actual"
        exit 1
    }
}

set -e

# Use the THIRD_PARTY_DIR environment variable set by the workflow.
if [ -z "$THIRD_PARTY_DIR" ]; then
    echo "Error: THIRD_PARTY_DIR environment variable is not set."
    exit 1
fi

# Installing the third-party software and the appropriate env variables.
pushd "$THIRD_PARTY_DIR" 2>/dev/null || { mkdir -p "$THIRD_PARTY_DIR"; pushd "$THIRD_PARTY_DIR"; }

# --- Reliable Stanford CoreNLP, Parser, and Postagger block ---

# 1. CoreNLP — official Hugging Face distribution.
if [[ ! -d "stanford-corenlp" ]]; then
    curl -fL --retry 5 --retry-all-errors \
        "https://huggingface.co/stanfordnlp/CoreNLP/resolve/main/stanford-corenlp-latest.zip" \
        -o "stanford-corenlp-latest.zip"
    unzip -q "stanford-corenlp-latest.zip"
    rm "stanford-corenlp-latest.zip"

    # Portable rename: BSD find on macOS does not support -execdir.
    extracted=""
    for d in stanford-corenlp-*/; do
        if [[ -d "$d" ]]; then
            extracted="$d"
            break
        fi
    done
    if [[ -z "$extracted" ]]; then
        echo "Error: no stanford-corenlp-* directory found after unzip."
        ls -la
        exit 1
    fi
    mv "$extracted" "stanford-corenlp"

    # Sanity check: the jar NLTK greps for must exist.
    if ! ls stanford-corenlp/stanford-corenlp-*.jar >/dev/null 2>&1; then
        echo "Error: stanford-corenlp jar not present after rename."
        ls -la stanford-corenlp
        exit 1
    fi
fi

# 2. Parser: Tsinghua mirror (verified to exist), integrity-checked.
stanford_parser_zip_name="stanford-parser-4.2.0.zip"
stanford_parser_sha256="8c2110c78f7f82b66bcf91089a18e415669eda4346bbd9a6e3bc2bde63e5fed1"
if [[ ! -d "stanford-parser" ]]; then
    curl -fL --retry 5 --retry-all-errors \
        "https://mirrors.tuna.tsinghua.edu.cn/macports/distfiles/stanford-parser/${stanford_parser_zip_name}" \
        -o "${stanford_parser_zip_name}"
    # This failed on macos: echo "${stanford_parser_sha256}  ${stanford_parser_zip_name}" | sha256sum -c
    verify_sha256 "${stanford_parser_sha256}" "${stanford_parser_zip_name}"
    unzip -q "${stanford_parser_zip_name}"
    rm "${stanford_parser_zip_name}"
    if [[ ! -d "stanford-parser-full-2020-11-17" ]]; then
        echo "Error: expected directory stanford-parser-full-2020-11-17 not found."
        exit 1
    fi
    mv "stanford-parser-full-2020-11-17" "stanford-parser"
fi

# 3. Postagger: BME mirror (verified to exist).
if [[ ! -d "stanford-postagger" ]]; then
    curl -fL --retry 5 --retry-all-errors \
        "http://sandbox.hlt.bme.hu/~gaebor/StanfordCoreNLP/stanford-postagger-full-2018-02-27.zip" \
        -o "stanford-postagger-full-2018-02-27.zip"
    unzip -q "stanford-postagger-full-2018-02-27.zip"
    rm "stanford-postagger-full-2018-02-27.zip"
    mv "stanford-postagger-full-2018-02-27" "stanford-postagger"
fi

# Download SENNA to $THIRD_PARTY_DIR/senna
# senna_file_name=$(curl -s 'https://ronan.collobert.com/senna/download.html' | grep -o 'senna-v.*.tgz' | head -n1)
if [[ "$(uname -s)" == "Linux" ]]; then
    senna_file_name=$(curl -s 'https://ronan.collobert.com/senna/download.html' | grep -o 'senna-v.*.tgz' | head -n1)
    senna_folder_name='senna'
    if [[ ! -d "${senna_folder_name}" ]]; then
        curl -L "https://ronan.collobert.com/senna/$senna_file_name" -o "${senna_file_name}"
        # wget -nv "https://ronan.collobert.com/senna/$senna_file_name"
        tar -xzf "${senna_file_name}"
        rm "${senna_file_name}"
    fi
else
    echo "Skipping SENNA download on $(uname -s)"
fi

# Download PROVER9 to $THIRD_PARTY_DIR/prover9
if [[ "$(uname -s)" == "Linux" ]]; then
    prover9_file_name="p9m4-v05.tar.gz"
    [[ ${prover9_file_name} =~ (.+)\.tar\.gz ]]
    prover9_folder_name=${BASH_REMATCH[1]}
    if [[ ! -d "${prover9_folder_name}" ]]; then
        curl -L "https://www.cs.unm.edu/~mccune/prover9/gui/$prover9_file_name" -o "${prover9_file_name}"
        tar -xzf "${prover9_file_name}"
        mv "${prover9_folder_name}" 'prover9'
        rm "${prover9_file_name}"
    fi
else
    echo "Skipping PROVER9 download on $(uname -s)"
fi

# Download MEGAM to $THIRD_PARTY_DIR/megam. hal3.name only redirects to the
# author's University of Maryland host, which some runners cannot reach via
# the redirector, so fetch there directly and check the sha256 (CWE-494).
if [[ "$(uname -s)" == "Linux" ]]; then
    megam_file_name="megam_i686.opt.gz"
    megam_sha256="ed2b00f425afb649b796beb25a016311b9a6586d176bcb4de31cb6468bf3a31d"
    [[ ${megam_file_name} =~ (.+)\.gz ]]
    megam_folder_name=${BASH_REMATCH[1]}
    if [[ ! -d "${megam_folder_name}" ]]; then
        curl -fL --retry 5 --retry-all-errors "https://users.umiacs.umd.edu/~hal3/megam/$megam_file_name" -o "${megam_file_name}"
        echo "${megam_sha256}  ${megam_file_name}" | sha256sum -c
        gunzip -vf "${megam_file_name}"
        mkdir -p "megam"
        mv "${megam_folder_name}" "megam/${megam_folder_name}"
        chmod -R 711 "megam/${megam_folder_name}"
    fi
else
    echo "Skipping MEGAM download on $(uname -s)"
fi

# Download Graphviz to $THIRD_PARTY_DIR/graphviz (Windows only: apt and brew
# install it on Linux and macOS). The portable zip comes from Graphviz's own
# release storage and is checked against its published sha256, so no package
# feed is in the loop (Chocolatey's answered 504 in 28 CI cells of 102 runs).
if [[ "$(uname -s)" == MINGW* || "$(uname -s)" == MSYS* ]]; then
    graphviz_version="16.1.0"
    graphviz_sha256="733e49626c492242eb8dca30ea627b6ead20710e207998c7933b4909d92d6abc"
    graphviz_file_name="windows_10_cmake_Release_Graphviz-${graphviz_version}-win64.zip"
    if [[ ! -d "graphviz" ]]; then
        curl -fL --retry 5 --retry-all-errors "https://gitlab.com/api/v4/projects/4207231/packages/generic/graphviz-releases/${graphviz_version}/${graphviz_file_name}" -o "${graphviz_file_name}"
        echo "${graphviz_sha256}  ${graphviz_file_name}" | sha256sum -c
        unzip -q "${graphviz_file_name}"
        rm "${graphviz_file_name}"
        mv "Graphviz-${graphviz_version}-win64" 'graphviz'
    fi
else
    echo "Skipping Graphviz download on $(uname -s)"
fi

# TADM requires `libtaopetsc.so` from PETSc v2.3.3, and likely has more
# tricky to install requirements, so we don't run tests for it.
# Download TADM to $THIRD_PARTY_DIR/tadm
# tadm_file_name="tadm-0.9.8.tgz"
# [[ ${tadm_file_name} =~ (.+)\.tgz ]]
# tadm_folder_name=${BASH_REMATCH[1]}
# if [[ ! -d "${tadm_folder_name}" ]]; then
#     curl -L "https://master.dl.sourceforge.net/project/tadm/tadm/tadm%200.9.8/$tadm_file_name?viasf=1" -o "${tadm_file_name}"
#     tar -xvzf "${tadm_file_name}"
#     rm "${tadm_file_name}"
#     chmod -R 711 "./tadm/bin/tadm"
# fi

# Download MaltParser to $THIRD_PARTY_DIR/maltparser
# malt_file_name=$(curl -s 'http://maltparser.org/download.html' | grep -o 'maltparser-.*\.tar.gz' | head -n1)
malt_file_name="maltparser-1.9.2.tar.gz"
[[ ${malt_file_name} =~ (.+)\.tar\.gz ]]
malt_folder_name=${BASH_REMATCH[1]}
if [[ ! -d "${malt_folder_name}" ]]; then
    curl -L "http://maltparser.org/dist/$malt_file_name" -o "${malt_file_name}"
    tar -xzf "${malt_file_name}"
    mv "${malt_folder_name}" 'maltparser'
    rm "${malt_file_name}"
fi

ls -l "$THIRD_PARTY_DIR"

popd
