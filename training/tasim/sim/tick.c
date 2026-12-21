// One control window. P0 force-speed envelope on the body motors, direct
// steering and wheel servos. Ground geom 0, body 1 is the floating base.
#include <mujoco/mujoco.h>
#include <math.h>

void tick(mjModel *m, mjData *d, const int *labels, const double *peak,
          const double *rate, const double *goal, double *normal,
          double *stats, const double *push, const double *up,
          int steps, int hand, double slew) {
    for (int i = 0; i < steps; ++i) {
        for (int k = 0; k < m->nu; ++k) {
            if (!rate[k]) {
                d->ctrl[k] = goal[k];
                continue;
            }
            int j = m->actuator_trnid[2*k];
            double ratio = d->qvel[m->jnt_dofadr[j]] / rate[k];
            m->actuator_forcerange[2*k] = -peak[k] * mju_clip(1+ratio, 0, 1);
            m->actuator_forcerange[2*k+1] = peak[k] * mju_clip(1-ratio, 0, 1);
            double step = slew * rate[k];
            d->ctrl[k] += mju_clip(goal[k]-d->ctrl[k], -step, step);
        }
        d->xfrc_applied[6] = push[2*i];
        d->xfrc_applied[7] = push[2*i+1];
        mj_step(m, d);
        for (int k = 0; k < hand+2; ++k) normal[k] = 0;
        double total = 0;
        int touch[hand+2];
        for (int k = 0; k < hand+2; ++k) touch[k] = 0;
        for (int k = 0; k < d->ncon; ++k) {
            int a = d->contact[k].geom[0], b = d->contact[k].geom[1];
            if (a && b) {
                // Deepest self-penetration in this control window, in metres.
                stats[10] = fmax(stats[10], -d->contact[k].dist);
                continue;
            }
            double f[6];
            mj_contactForce(m, d, k, f);
            touch[labels[a+b]] = 1;
            normal[labels[a+b]] += f[0];
            total += f[0];
        }
        int all = 1, any = 0;
        for (int k = 2; k < hand; ++k) {
            all &= touch[k];
            any |= touch[k];
        }
        stats[0] = fmin(stats[0], mju_dot3(d->xmat + 15, up)); // min up cosine
        stats[1] += touch[hand+1];              // outside whitelist
        stats[2] += touch[hand+1] || touch[hand] || touch[0] || touch[1];
        stats[3] += total == 0;
        stats[4] += all;
        stats[5] = fmax(stats[5], total);
        stats[6] += touch[hand];
        stats[7] += any || touch[hand] || touch[hand+1];
        stats[8] += normal[0] > 1e-4 && normal[1] > 1e-4;
        stats[9] = fmin(stats[9], d->xpos[5]);
    }
}
