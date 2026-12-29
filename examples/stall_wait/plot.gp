# Charts of stall times and waits; run through plot.sh, which sets DATA, OUT,
# VENUE, and STALLS.

WOMEN = "#c2571a"
MEN   = "#1f5f99"
INK   = "#333333"
MUTED = "#6b6a64"
PAPER = "#fbfaf7"

file(group, table) = sprintf("%s/%s-%s.tsv", DATA, group, table)

set terminal svg size 640,460 font "Helvetica,17" background PAPER
set encoding utf8
set datafile separator "\t"
set border 3 lc rgb MUTED
set tics nomirror out scale 0.5 textcolor rgb INK
set grid ytics lc rgb "#d4d3cb" lt 1 lw 0.6
set title textcolor rgb INK font "Helvetica,19"
set key top right textcolor rgb INK samplen 3 spacing 1.2

set style line 1 lc rgb WOMEN lw 2.5
set style line 2 lc rgb MEN lw 2.5

# How long people stay.
set output OUT."/stall-stays.svg"
set title "distribution of time spent in a ".VENUE." toilet stall, japan"
set xlabel "minutes in the stall" textcolor rgb INK
# Each point is the share of stays in a 15-second window.
set ylabel "% of stays" textcolor rgb INK
set xrange [0:12]
set xtics 2
set yrange [0:*]
plot file("women", "stays") skip 1 using ($1/60):2 with lines ls 1 title "women", \
     file("men", "stays") skip 1 using ($1/60):2 with lines ls 2 title "men"

# Average stay, and how much it differs between washrooms.
set output OUT."/stall-mean.svg"
set title "average stay at a ".VENUE." in japan, with 80% range"
set xlabel "minutes in the stall"
unset ylabel
set xrange [0:7.5]
set xtics 1
set yrange [0.4:2.6]
set ytics ("women" 2, "men" 1)
unset grid
set grid xtics lc rgb "#d4d3cb" lt 1 lw 0.6
unset key
clock(secs) = sprintf("%d:%02d", int(secs + 0.5) / 60, int(secs + 0.5) % 60)
plot file("women", "mean") skip 1 using ($1/60):(2):($2/60):($3/60) with xerrorbars lc rgb WOMEN lw 2.5 pt 7 ps 1, \
     file("men", "mean") skip 1 using ($1/60):(1):($2/60):($3/60) with xerrorbars lc rgb MEN lw 2.5 pt 7 ps 1, \
     file("women", "mean") skip 1 using ($1/60):(2):(clock($1)) with labels offset 0,1 textcolor rgb INK, \
     file("men", "mean") skip 1 using ($1/60):(1):(clock($1)) with labels offset 0,1 textcolor rgb INK

# Wait by line length.
set output OUT."/stall-wait.svg"
set title "typical wait behind a line for ".STALLS." ".VENUE." toilet stalls, japan"
set xlabel "people ahead of you"
set ylabel "minutes until you get a stall" textcolor rgb INK
set xrange [0:20]
set xtics 5
set yrange [0:*]
set ytics auto
unset grid
set grid ytics lc rgb "#d4d3cb" lt 1 lw 0.6
set key top left textcolor rgb INK samplen 3 spacing 1.2 reverse Left
plot file("men", "wait") skip 1 using 1:($3/60) with lines ls 2 title "men", \
     file("women", "wait") skip 1 using 1:($3/60) with lines ls 1 title "women"
