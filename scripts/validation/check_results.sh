#!/usr/bin/env bash
# Validate measured rows; optional A/B settings and iteration comparison.
set -euo pipefail
reference=
if [[ ${1:-} == --reference ]]; then reference=${2:?Missing reference CSV}; shift 2; fi
(( $# > 0 )) || { echo 'Supply CSV files' >&2; exit 1; }
files=("$@")
[[ -z $reference ]] || files=("$reference" "${files[@]}")
for file in "${files[@]}"; do [[ -s $file ]] || { echo "Missing/empty CSV: $file" >&2; exit 1; }; done
awk -v reference="$reference" '
function fail(message) { print "FAIL: " message > "/dev/stderr"; failed=1; exit 1 }
function splitcsv(line, fields, i,c,quoted,n,value) {
  sub(/\r$/, "", line); n=1; value=""; quoted=0;
  for (i=1;i<=length(line);i++) {
    c=substr(line,i,1);
    if (c=="\"") {
      if (quoted && substr(line,i+1,1)=="\"") {value=value "\""; i++}
      else quoted=!quoted;
    } else if (c=="," && !quoted) {fields[n++]=value; value=""}
    else value=value c;
  }
  if (quoted) fail(FILENAME ": unterminated quote");
  fields[n]=value; return n;
}
function numeric(value) { return value ~ /^[+-]?([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$/ && tolower(sprintf("%.17g",value+0)) !~ /(inf|nan)/ }
function abs(value) { return value<0 ? -value : value }
FNR==1 {
  delete header; delete row;
  columns=splitcsv($0,row);
  for (i=1;i<=columns;i++) header[row[i]]=i;
  required="matrix n nnz ordering solver rhs rtol atol max_iterations iterations relative_residual status correct solve_ms";
  nrequired=split(required, names, " ");
  for (i=1;i<=nrequired;i++) if (!(names[i] in header)) fail(FILENAME ": missing " names[i]);
  files[FILENAME]=1; next;
}
{
  delete row;
  if (splitcsv($0,row)!=columns) fail(FILENAME ": mismatched column count");
  residual=row[header["relative_residual"]]; tolerance=row[header["rtol"]]; time=row[header["solve_ms"]];
  if (row[header["status"]]!="converged" || row[header["correct"]]!="1" ||
      !numeric(residual) || !numeric(tolerance) || residual+0<0 || tolerance+0<0 || residual+0>tolerance+0 ||
      !numeric(time) || time+0<0) fail(FILENAME ": failed residual/status/timing at row " FNR);
  iteration=row[header["iterations"]];
  if (iteration !~ /^[0-9]+$/) fail(FILENAME ": invalid iterations");
  rows[FILENAME]++;
  key="";
  nkeys=split("matrix n nnz ordering solver rhs rtol atol max_iterations", keys, " ");
  for(i=1;i<=nkeys;i++) {
    value=row[header[keys[i]]];
    if (keys[i]=="rtol" || keys[i]=="atol") value=sprintf("%.17g",value+0);
    key=key SUBSEP value;
  }
  if (reference!="") {
    if(FILENAME==reference) { reference_values[key,++reference_count[key]]=iteration+0; }
    else {
      candidates[FILENAME,key]=1;
      candidate_values[FILENAME,key,++candidate_count[FILENAME,key]]=iteration+0;
    }
  }
}
END {
  if(failed) exit 1;
  for(file in files) if(!rows[file]) fail(file ": no measured rows");
  if(reference!="") {
    for(key in reference_count) {
      count=reference_count[key];
      for(i=1;i<=count;i++) for(j=i+1;j<=count;j++)
        if(reference_values[key,i]>reference_values[key,j]) {
          value=reference_values[key,i]; reference_values[key,i]=reference_values[key,j]; reference_values[key,j]=value;
        }
      middle=int((count+1)/2);
      median=(count%2) ? reference_values[key,middle] : (reference_values[key,middle]+reference_values[key,middle+1])/2;
      limit=(median*.05>2) ? median*.05 : 2;
      for(file in files) if(file!=reference) {
        if(!((file SUBSEP key) in candidates)) fail(file ": A/B settings or input differ");
        for(i=1;i<=candidate_count[file,key];i++)
          if(abs(candidate_values[file,key,i]-median)>limit) fail(file ": A/B iteration drift exceeds 5% (minimum 2)");
      }
    }
    for(combined in candidates) {
      split(combined,parts,SUBSEP); file=parts[1];
      key=substr(combined,length(file)+2);
      if(!(key in reference_count)) fail(file ": extra A/B settings or input");
    }
  }
  for(file in files) print "PASS " file ": " rows[file] " certified rows";
}' "${files[@]}"
