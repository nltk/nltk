#!/usr/bin/env bash
# This install script is used in our GitHub Actions CI.
# See .github/workflows/ci.yml

set -e

# Verify a downloaded file against a pinned SHA-256 digest, portable
# across Linux (sha256sum) and macOS (shasum). Refuse to use the file
# when the digest does not match (CWE-494).
verify_sha256() {
    local expected="$1" file="$2" actual
    if command -v sha256sum >/dev/null 2>&1; then
        actual=$(sha256sum "$file" | cut -d' ' -f1)
    elif command -v shasum >/dev/null 2>&1; then
        actual=$(shasum -a 256 "$file" | cut -d' ' -f1)
    else
        echo "Error: no SHA-256 tool (sha256sum or shasum) available to verify $file." >&2
        exit 1
    fi
    if [[ "$actual" != "$expected" ]]; then
        echo "Error: SHA-256 mismatch for $file:" >&2
        echo "  expected: $expected" >&2
        echo "  actual:   $actual" >&2
        exit 1
    fi
    echo "SHA-256 verified for $file"
}

# Pre-flight health check for a download URL (#4051): fail in seconds,
# with the URL named, when a host is unreachable, instead of hanging
# or dying partway through a large download with a bare curl error.
preflight_check() {
    local url="$1"
    echo "Pre-flight check: $url"
    if ! curl -fsIL --connect-timeout 10 --max-time 30 "$url" >/dev/null; then
        echo "Error: pre-flight check failed, $url is unreachable." >&2
        echo "The third-party host may be down; re-run the job once it recovers." >&2
        exit 1
    fi
}

# Download a pinned file: pre-flight check first, fail on HTTP errors,
# then verify the pinned SHA-256 digest before the caller extracts
# anything. Transfers that close early are resumed with a range
# request rather than restarted, because some mirrors (the BME
# postagger host, observed 2026-12-06) consistently drop large
# transfers a few MB short; a host that cannot resume is retried
# from scratch instead.
download_pinned() {
    local url="$1" file="$2" sha256="$3" attempt rc
    preflight_check "$url"
    for attempt in 1 2 3 4 5; do
        rc=0
        if [[ -s "$file" ]]; then
            curl -fL -C - --connect-timeout 10 "$url" -o "$file" || rc=$?
            if [[ "$rc" == 33 ]]; then
                # The server does not support resuming; start over.
                rm -f "$file"
                continue
            fi
        else
            curl -fL --connect-timeout 10 "$url" -o "$file" || rc=$?
        fi
        [[ "$rc" == 0 ]] && break
        if [[ "$attempt" == 5 ]]; then
            echo "Error: download of $url failed after 5 attempts." >&2
            exit 1
        fi
        echo "Download of $file interrupted; resuming (attempt $((attempt + 1)) of 5)." >&2
    done
    verify_sha256 "$sha256" "$file"
}

# Use the THIRD_PARTY_DIR environment variable set by the workflow.
if [ -z "$THIRD_PARTY_DIR" ]; then
    echo "Error: THIRD_PARTY_DIR environment variable is not set."
    exit 1
fi

# Installing the third-party software and the appropriate env variables.
pushd "$THIRD_PARTY_DIR" 2>/dev/null || { mkdir -p "$THIRD_PARTY_DIR"; pushd "$THIRD_PARTY_DIR"; }

# Download nltk stanford dependencies. nlp.stanford.edu has been
# unreachable (#4051), so the Stanford tools come from the working
# sources adopted in #4052, each verified against a pinned SHA-256
# digest computed from the file that source serves.
# Downloaded to $THIRD_PARTY_DIR/stanford-corenlp
# CoreNLP comes from Stanford's official Hugging Face distribution,
# pinned to a fixed revision so the digest below stays meaningful; the
# "latest" file it serves at that revision is CoreNLP 4.6.0.
stanford_corenlp_package_zip_name="stanford-corenlp-latest.zip"
stanford_corenlp_sha256="761ed3020fcfd3e05222848d4240fa7029459e7efcf01f1c01e381cc0a3be597"
if [[ ! -d 'stanford-corenlp' ]]; then
    download_pinned "https://huggingface.co/stanfordnlp/CoreNLP/resolve/c0026d06d552f0ca543a9c42cf697afac87c27fc/$stanford_corenlp_package_zip_name" "${stanford_corenlp_package_zip_name}" "${stanford_corenlp_sha256}"
    unzip -q "${stanford_corenlp_package_zip_name}"
    rm "${stanford_corenlp_package_zip_name}"
    # The extracted directory is versioned (stanford-corenlp-4.6.0);
    # find it rather than assuming a name.
    stanford_corenlp_extracted=""
    for d in stanford-corenlp-*/; do
        if [[ -d "$d" ]]; then
            stanford_corenlp_extracted="$d"
            break
        fi
    done
    if [[ -z "$stanford_corenlp_extracted" ]]; then
        echo "Error: no stanford-corenlp-* directory found after unzip." >&2
        exit 1
    fi
    mv "${stanford_corenlp_extracted}" 'stanford-corenlp'
    if ! ls stanford-corenlp/stanford-corenlp-*.jar >/dev/null 2>&1; then
        echo "Error: stanford-corenlp jar not present after rename." >&2
        exit 1
    fi
fi

# Downloaded to $THIRD_PARTY_DIR/stanford-parser
# Parser 4.2.0 from the MacPorts mirror at Tsinghua University; its
# digest matches the one recorded in #4052.
stanford_parser_package_zip_name="stanford-parser-4.2.0.zip"
stanford_parser_sha256="8c2110c78f7f82b66bcf91089a18e415669eda4346bbd9a6e3bc2bde63e5fed1"
stanford_parser_package_name="stanford-parser-full-2020-11-17"
if [[ ! -d 'stanford-parser' ]]; then
    download_pinned "https://mirrors.tuna.tsinghua.edu.cn/macports/distfiles/stanford-parser/$stanford_parser_package_zip_name" "${stanford_parser_package_zip_name}" "${stanford_parser_sha256}"
    unzip -q "${stanford_parser_package_zip_name}"
    rm "${stanford_parser_package_zip_name}"
    mv "${stanford_parser_package_name}" 'stanford-parser'
fi

# Downloaded to $THIRD_PARTY_DIR/stanford-postagger
# Postagger full-2018-02-27 from the BME mirror. That host serves plain
# HTTP only, so the pinned digest is what makes this download safe to
# use (CWE-494).
stanford_tagger_package_zip_name="stanford-postagger-full-2018-02-27.zip"
stanford_tagger_sha256="d8a70a9c4563d148e86669c6e163536a66cdbe41f96aea430b768520c2c4ff0e"
[[ ${stanford_tagger_package_zip_name} =~ (.+)\.zip ]]
stanford_tagger_package_name=${BASH_REMATCH[1]}
if [[ ! -d 'stanford-postagger' ]]; then
    download_pinned "http://sandbox.hlt.bme.hu/~gaebor/StanfordCoreNLP/$stanford_tagger_package_zip_name" "${stanford_tagger_package_zip_name}" "${stanford_tagger_sha256}"
    unzip -q "${stanford_tagger_package_zip_name}"
    rm "${stanford_tagger_package_zip_name}"
    mv "${stanford_tagger_package_name}" 'stanford-postagger'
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
    prover9_sha256="451a05179fcb025b666ec992cd45e0d71dac26e43c1fca814747bef541a040b4"
    [[ ${prover9_file_name} =~ (.+)\.tar\.gz ]]
    prover9_folder_name=${BASH_REMATCH[1]}
    if [[ ! -d "${prover9_folder_name}" ]]; then
        download_pinned "https://www.cs.unm.edu/~mccune/prover9/gui/$prover9_file_name" "${prover9_file_name}" "${prover9_sha256}"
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
        preflight_check "https://users.umiacs.umd.edu/~hal3/megam/$megam_file_name"
        curl -fL --retry 5 --retry-all-errors "https://users.umiacs.umd.edu/~hal3/megam/$megam_file_name" -o "${megam_file_name}"
        verify_sha256 "${megam_sha256}" "${megam_file_name}"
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
        preflight_check "https://gitlab.com/api/v4/projects/4207231/packages/generic/graphviz-releases/${graphviz_version}/${graphviz_file_name}"
        curl -fL --retry 5 --retry-all-errors "https://gitlab.com/api/v4/projects/4207231/packages/generic/graphviz-releases/${graphviz_version}/${graphviz_file_name}" -o "${graphviz_file_name}"
        verify_sha256 "${graphviz_sha256}" "${graphviz_file_name}"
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
malt_sha256="e17591465006ac96dc93bf8db5cea05eb08e154377fc3c3278611c5218861590"
[[ ${malt_file_name} =~ (.+)\.tar\.gz ]]
malt_folder_name=${BASH_REMATCH[1]}
if [[ ! -d "${malt_folder_name}" ]]; then
    download_pinned "http://maltparser.org/dist/$malt_file_name" "${malt_file_name}" "${malt_sha256}"
    tar -xzf "${malt_file_name}"
    mv "${malt_folder_name}" 'maltparser'
    rm "${malt_file_name}"
fi

ls -l "$THIRD_PARTY_DIR"

popd
