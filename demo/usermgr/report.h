#ifndef REPORT_H
#define REPORT_H

#include <stdio.h>

typedef struct {
    char host[64];
    int port;
    int enabled;
} monitor_cfg_t;

typedef struct {
    size_t total;
    size_t admins;
    size_t locked;
} report_stats_t;

int monitor_load_config(const char *path, monitor_cfg_t *cfg);
void report_collect(report_stats_t *st);
void report_print(const report_stats_t *st, FILE *out);
int report_send_stats(const monitor_cfg_t *cfg, const report_stats_t *st);
void report_run(const monitor_cfg_t *cfg);
void report_session_metrics(const char *login);

#endif
