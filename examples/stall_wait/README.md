# How long will you wait for a toilet stall?

This example predicts your wait from what you can see (the stalls and the people
ahead of you) and published measurements of how long people occupy a stall.

```sh
cargo run --release --features parallel --example stall_wait -- --ahead 10
```

```text
Stalls: women, office, japan
3 stalls, all taken; 10 ahead of you

Your wait (min:sec)
  typical        6:51
  80% of cases   4:09 to 11:17
  over 5 min     79%
  over 10 min    16%
  rule of thumb  6:18

What the line tells you       before (80% range)    after (80% range)
  mean stall time here, sec   98 (68-140)           108 (77-153)
  arrivals per minute         1.2 (0.6-2.2)         1.5 (1.1-2.1)

2043 effective matches among 230000 simulated washrooms
```

`--sweep` compares line lengths, and `--help` lists every option. `plot.sh`
draws charts of men and women in Japan with gnuplot:

```sh
examples/stall_wait/plot.sh /tmp/stall-plots
```

`web.rs` runs the same model in a browser. `build-web.sh` compiles it to
WebAssembly, which needs `rustup target add wasm32-unknown-unknown`:

```sh
examples/stall_wait/build-web.sh /tmp/stall-web
```

## What the data says

- **Stall times are a mix of short and long stays.** Two lognormals fit better
  than one lognormal or a gamma for both sexes at all six sites measured [1].
  Women's stalls are mostly short stays (a centre near 60-90 s) with a long
  tail. Men's are mostly long stays (near 5 min), because urinals take the short
  ones.
- **The shape carries over between venues.** The airport's fitted shape, scaled
  only in its mean, matches six malls with 8.84 million uses: the men's median
  is 244 s in both, and 9-10% of men's stays pass ten minutes in both. A test
  checks this.
- **Sex matters most, then venue.** Men hold a stall 2.2 to 3.3 times as long as
  women. Washrooms of the same kind also differ: six offices averaged from 79 s
  to 154 s for women.
- **Region matters less than it first appears.** Western in-stall timings date
  from the 1970s and look short beside modern Japanese ones. Against Japanese
  figures of their own era they are within about 10%.

| Mean stall time, Japan | Women (s) | Men (s) | Source |
| :--- | ---: | ---: | :--- |
| Office | 98 | 326 | [2] |
| University | 124 | 353 | [2] |
| Airport | 123 | 299 | [1, 3] |
| Mall | 133 | 329 | [4] |
| Station | 166 | 368 | [2, 5] |
| Motorway rest area | 117 | 264 | [6] |
| Theatre (derived) | 108 | 268 | [4, 7, 8] |

| Multiplier | Women | Men | Source |
| :--- | ---: | ---: | :--- |
| North America | 1.02 | 0.94 | [7, 9, 10] |
| United Kingdom | 0.89 | 0.89 | [9, 10] |
| Taiwan | 0.78 | no data | [11] |
| Winter / summer | ±4.7% | ±5.7% | [1, 4] |
| Weekday / weekend, malls | 1.02 / 0.98 | 1.05 / 0.93 | [4] |
| Squat toilet | 0.80 | 0.87 | [2] |

The program multiplies the venue's mean by these factors, as if each acted
independently. No study timed most combinations, such as squat toilets at a UK
station in winter, so treat those answers as extrapolations. It refuses only
settings for which a factor has no source: men's stalls in Taiwan, and weekdays
or weekends outside malls.

## Does a long line mean slow stalls?

Partly. A line grows when many people come or when stays are long, and the line
length alone cannot separate the two. The model divides the evidence by how much
each one varies between washrooms. Arrivals vary more (log standard deviation
0.48, against 0.07 to 0.28 for stall times), so they take most of the blame.

For a women's office washroom with 3 stalls:

| Ahead of you | Mean stall time here | Typical wait | Typical wait without the update |
| ---: | ---: | ---: | ---: |
| 0 | 96 s | 0:21 | 0:23 |
| 3 | 103 s | 2:12 | 2:08 |
| 10 | 108 s | 6:51 | 6:04 |
| 20 | 112 s | 13:25 | 11:51 |

The update matters most for the bad cases: with 10 ahead, the 90th percentile
rises from 9:14 to 11:17. At an airport, where washrooms resemble one another,
the same line moves the stall time by about 2%.

Field data points the same way. On days when one airport's stalls were all taken
more often, stays were longer: the fitted slope is 40 s for women and 137 s for
men between never full and always full [3]. That is a correlation; long stays
also fill the stalls.

## Method

One tick is one second. A `street` agent sends people at random (Poisson)
times, and a `washroom` agent runs the stalls and a single first-come line.

1. Draw this washroom's mean stall time and its arrival rate from their priors.
2. Simulate the busy period up to the moment you arrive.
3. Drop the run unless every stall is taken and exactly `--ahead` people wait.
4. Run on until you get a stall, and record the wait.

The surviving runs are draws from the posterior. They carry everything the line
implies: slower stays, more arrivals, and the time already spent by the people
in the stalls. Half the arrival rates are drawn near the rate that would build
your line, and weights correct for it, which keeps long lines affordable.

## Assumptions to know about

- **The arrival prior rests on five washrooms** that averaged 36% to 114% of
  capacity in busy hours [3, 4, 5].
- **Regions outside Japan are extrapolated.** Each rests on one or two studies
  from 1971 to 2011, and assumes stall times have grown since as they did in
  Japan. The model widens its uncertainty for them.
- **The North American figure for men could go either way.** Its US study timed
  men at an airport, but Japan has no airport figure from that era. Compared with
  Japanese offices it gives 0.94, and with malls 1.05. The figure for women rests
  on the Canadian mall alone.
- **Malls, rest areas, and theatres borrow the airport's shape,** and venues
  with too few sites borrow the malls' spread between washrooms.
- **The theatre is derived** from a Canadian theatre and mall timed by one
  author. Its men's figure uses the women's ratio.
- **Five seconds between occupants** is a guess, not a measurement
  (`--turnover-secs`).
- **Arrivals are steady** for the busy period (`--busy-mins`). Trains and
  lectures release people in bursts, which this leaves out.
- **Nobody gives up, cuts in, or hurries** because of the line.

Several well-known figures are left out because they time the whole visit,
including washing and waiting, not the stall: Rawls' four US sites, a North
American airport (136 s for men, 166 s for women) [12], and probably Hong Kong's
government survey (117 s and 157 s) [13].

## Sources

1. Takahashi, Kinoshita, Hikita (2020). [Fixture requirements for restrooms, part 2](https://www.jstage.jst.go.jp/article/shasetaikai/2020.1/0/2020.1_117/_article/-char/ja). SHASE. Figure 11 has the fitted mixtures.
2. Takahashi, Kinoshita, Hikita (2022). [Factors behind longer occupancy times](https://www.jstage.jst.go.jp/article/shasetaikai/2022.1/0/2022.1_25/_article/-char/ja). SHASE. Six offices, a university, an airport, and a station.
3. Hikita, Takahashi, Suematsu (2019). [Seasonal variation of occupancy time in an international airport](https://vri.co.jp/pdf/thesis/t1901.pdf). AIJ. 1.56 million uses.
4. Vector Research Institute (2025). [Restroom use in commercial facilities](https://vri.co.jp/case/restroom_usage). 8.84 million uses at six malls.
5. Kinoshita et al. (2014). [Station toilet sizing with concentrated arrivals](https://vri.co.jp/pdf/thesis/t1403.pdf). AIJ.
6. Japanese transport ministry (2026). [Guideline on toilet fixture counts](https://www.mlit.go.jp/report/press/content/002006096.pdf), table 1-8.
7. Henning (1977). [Public washrooms in a suburban shopping plaza](https://doi.org/10.4224/20359222). NRC Canada.
8. Henning (1975). [Washroom facilities in a theatre complex](https://doi.org/10.4224/20375576). NRC Canada.
9. Kose (2024). [Sanitary fixtures installed in Japan](https://www.irbnet.de/daten/iconda/CIB_DC40669.pdf). CIB W062. Table 1 has the 1983-era Japanese figures.
10. Rawls (1988). [Restroom usage in selected public buildings](https://vtechworks.lib.vt.edu/items/0ab3b38f-6b97-48f9-b772-3926f8950f9e). Virginia Tech. Its review gives the stall times of Davidson and Courtney (1976, UK offices) and McCall, Gleye, and Singer (1971, men at a major airport, Illinois Institute of Technology).
11. Liao et al. (2011). [Toilet equipment in MRT stations](https://www.irbnet.de/daten/iconda/CIB_DC24001.pdf). CIB W062. 1,904 women in Taipei.
12. Gwynne et al. (2019). [Bathroom dwell time at an airport](https://doi.org/10.1016/j.jobe.2019.100751). Journal of Building Engineering.
13. Hong Kong Legislative Council (2015). [Paper CB(1)185/15-16](https://www.legco.gov.hk/yr15-16/english/hc/papers/hc20151120cb1-185-e.pdf), paragraph 18.
