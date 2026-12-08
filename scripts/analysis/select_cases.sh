#!/usr/bin/env bash
# Choose original-order tuning winners; all measured repetitions must pass.
set -euo pipefail
expected=${1:?}; output=${2:?}; shift 2
awk -F, -v expected="$expected" '
function numeric(x) {return x ~ /^[+-]?([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$/ && tolower(sprintf("%.17g",x+0)) !~ /(nan|inf)/}
FNR==1 {
  delete h; for(i=1;i<=NF;i++) h[$i]=i;
  required="ordering backend correct status relative_residual rtol verified_solve_ms repeat";
  nr=split(required,fields," ");
  for(i=1;i<=nr;i++) if(!(fields[i] in h)) { print "Missing tuning field: " fields[i] > "/dev/stderr"; failed=1; exit 1 }
  next
}
{
  for(i=1;i<=NF;i++) { sub(/^"/,"",$i); sub(/"$/,"",$i) }
  if($(h["ordering"])!="original") next;
  gpu=(("spmv" in h) && $(h["spmv"])!=""); backend=$(h["backend"]);
  threads=("threads" in h) ? $(h["threads"]) : 0;
  kind=gpu ? $(h["spmv"]) : backend;
  lanes=gpu ? $(h["lanes"]) : 0;
  key=gpu SUBSEP kind SUBSEP threads SUBSEP lanes;
  family[key]=gpu ? "gpu" : (threads==1 ? "single" : "parallel");
  kinds[key]=kind; widths[key]=lanes; counts[key]=threads;
  n[key]++; times[key,n[key]]=$(h["verified_solve_ms"])+0;
  if(seen[key,$(h["repeat"])]++) bad[key]=1;
  if(!numeric($(h["verified_solve_ms"])) || $(h["verified_solve_ms"])+0<0 || !numeric($(h["relative_residual"]))) bad[key]=1;
  if($(h["correct"])!="1" || $(h["status"])!="converged" || $(h["relative_residual"])+0>$(h["rtol"])+0) bad[key]=1;
}
END {
  if(failed) exit 1;
  for(key in n) {
    if(n[key]!=expected || bad[key]) continue;
    for(i=1;i<=n[key];i++) for(j=i+1;j<=n[key];j++) if(times[key,i]>times[key,j]) {
      temp=times[key,i]; times[key,i]=times[key,j]; times[key,j]=temp;
    }
    middle=int((n[key]+1)/2);
    median=(n[key]%2) ? times[key,middle] : (times[key,middle]+times[key,middle+1])/2;
    f=family[key];
    if(!(f in best) || median<best[f]) {best[f]=median; winner[f]=key}
  }
  if(!("single" in winner) || !("parallel" in winner) || !("gpu" in winner)) {
    print "No fully passing tuning configuration for all three backends" > "/dev/stderr"; exit 1;
  }
  single=kinds[winner["single"]]=="serial" ? "serial" : "openmp";
  printf "%s\t%s\t%s\t%s\n",single,counts[winner["parallel"]],kinds[winner["gpu"]],widths[winner["gpu"]];
}' "$@" > "$output"
