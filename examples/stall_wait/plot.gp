# Charts of stall times and waits; run through plot.sh, which sets DATA, OUT,
# VENUE, and STALLS.

WOMEN = "#c2571a"
MEN   = "#1f5f99"
INK   = "#333333"
MUTED = "#6b6a64"
PAPER = "#fbfaf7"
NOTE  = "USA (est.): scaled from 1970s US and Canadian studies"

file(group, table) = sprintf("%s/%s-%s.tsv", DATA, group, table)

set terminal svg size 640,460 font "Helvetica,17" background PAPER
set encoding utf8
set datafile separator "\t"
set border 3 lc rgb MUTED
set tics nomirror out scale 0.5 textcolor rgb INK
set grid ytics lc rgb "#d4d3cb" lt 1 lw 0.6
set title textcolor rgb INK font "Helvetica,19"
set key top right textcolor rgb INK samplen 3 spacing 1.2
set bmargin 5.2
set label 1 NOTE at screen 0.985, screen 0.03 right textcolor rgb MUTED font "Helvetica,13"

set style line 1 lc rgb WOMEN lw 2.5 dt 1
set style line 2 lc rgb WOMEN lw 2.5 dt (8, 5)
set style line 3 lc rgb MEN lw 2.5 dt 1
set style line 4 lc rgb MEN lw 2.5 dt (8, 5)

# How long people stay.
set output OUT."/stall-stays.svg"
set title "How long people stay in a ".VENUE." toilet stall"
set xlabel "Minutes in the stall" textcolor rgb INK
set ylabel "% of stays, per 15 seconds" textcolor rgb INK
set xrange [0:12]
set xtics 2
set yrange [0:*]
plot file("women-japan", "stays") skip 1 using ($1/60):2 with lines ls 1 title "Women, Japan", \
     file("women-north-america", "stays") skip 1 using ($1/60):2 with lines ls 2 title "Women, USA (est.)", \
     file("men-japan", "stays") skip 1 using ($1/60):2 with lines ls 3 title "Men, Japan", \
     file("men-north-america", "stays") skip 1 using ($1/60):2 with lines ls 4 title "Men, USA (est.)"

# Average stay, and how much it differs between washrooms.
set output OUT."/stall-mean.svg"
set title "Average stay at a ".VENUE.", with 80% range"
set xlabel "Minutes in the stall"
unset ylabel
set xrange [0:7.5]
set xtics 1
set yrange [0.4:4.6]
set ytics ("Women, Japan" 4, "Women, USA (est.)" 3, "Men, Japan" 2, "Men, USA (est.)" 1)
unset grid
set grid xtics lc rgb "#d4d3cb" lt 1 lw 0.6
unset key
clock(secs) = sprintf("%d:%02d", int(secs + 0.5) / 60, int(secs + 0.5) % 60)
plot file("women-japan", "mean") skip 1 using ($1/60):(4):($2/60):($3/60) with xerrorbars lc rgb WOMEN lw 2.5 pt 7 ps 1, \
     file("women-north-america", "mean") skip 1 using ($1/60):(3):($2/60):($3/60) with xerrorbars lc rgb WOMEN lw 2.5 pt 6 ps 1, \
     file("men-japan", "mean") skip 1 using ($1/60):(2):($2/60):($3/60) with xerrorbars lc rgb MEN lw 2.5 pt 7 ps 1, \
     file("men-north-america", "mean") skip 1 using ($1/60):(1):($2/60):($3/60) with xerrorbars lc rgb MEN lw 2.5 pt 6 ps 1, \
     file("women-japan", "mean") skip 1 using ($1/60):(4):(clock($1)) with labels offset 0,1 textcolor rgb INK, \
     file("women-north-america", "mean") skip 1 using ($1/60):(3):(clock($1)) with labels offset 0,1 textcolor rgb INK, \
     file("men-japan", "mean") skip 1 using ($1/60):(2):(clock($1)) with labels offset 0,1 textcolor rgb INK, \
     file("men-north-america", "mean") skip 1 using ($1/60):(1):(clock($1)) with labels offset 0,1 textcolor rgb INK

# Wait by line length.
set output OUT."/stall-wait.svg"
set title "Typical wait behind a line for ".STALLS." ".VENUE." toilet stalls"
set xlabel "People ahead of you"
set ylabel "Minutes until you get a stall" textcolor rgb INK
set xrange [0:20]
set xtics 5
set yrange [0:*]
set ytics auto
unset grid
set grid ytics lc rgb "#d4d3cb" lt 1 lw 0.6
set key top left textcolor rgb INK samplen 3 spacing 1.2 reverse Left
plot file("men-japan", "wait") skip 1 using 1:($3/60) with lines ls 3 title "Men, Japan", \
     file("men-north-america", "wait") skip 1 using 1:($3/60) with lines ls 4 title "Men, USA (est.)", \
     file("women-north-america", "wait") skip 1 using 1:($3/60) with lines ls 2 title "Women, USA (est.)", \
     file("women-japan", "wait") skip 1 using 1:($3/60) with lines ls 1 title "Women, Japan"
