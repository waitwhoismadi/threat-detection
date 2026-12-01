#include <stdio.h>
#include <string.h>
#include <time.h>

#include "usermgr.h"
#include "audit.h"

#define AUDIT_MAX_SIZE (1024L * 1024L)

static FILE *g_audit;
static char g_audit_path[PATH_MAX_LEN];

int audit_open(const char *path)
{
    snprintf(g_audit_path, sizeof g_audit_path, "%s", path);
    g_audit = fopen(path, "a");
    if (g_audit == NULL) {
        fprintf(stderr, "cannot open audit log %s\n", path);
        return -1;
    }
    return 0;
}

static void audit_rotate(void)
{
    char old_path[PATH_MAX_LEN + 4];
    long size;

    if (g_audit == NULL || fseek(g_audit, 0L, SEEK_END) != 0)
        return;
    size = ftell(g_audit);
    if (size < AUDIT_MAX_SIZE)
        return;
    fclose(g_audit);
    snprintf(old_path, sizeof old_path, "%s.1", g_audit_path);
    remove(old_path);
    rename(g_audit_path, old_path);
    g_audit = fopen(g_audit_path, "a");
}

void audit_log(const char *event, const char *login)
{
    time_t now;
    struct tm *tm;
    char ts[32];

    if (g_audit == NULL)
        return;
    audit_rotate();
    if (g_audit == NULL)
        return;
    now = time(NULL);
    tm = localtime(&now);
    if (tm == NULL || strftime(ts, sizeof ts, "%Y-%m-%d %H:%M:%S", tm) == 0)
        snprintf(ts, sizeof ts, "%ld", (long)now);
    fprintf(g_audit, "%s\t%s\t%s\n", ts, login != NULL ? login : "-", event);
    fflush(g_audit);
}

void audit_close(void)
{
    if (g_audit != NULL) {
        fclose(g_audit);
        g_audit = NULL;
    }
}
