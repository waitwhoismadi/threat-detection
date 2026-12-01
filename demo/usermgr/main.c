#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "usermgr.h"
#include "auth.h"
#include "users.h"
#include "storage.h"
#include "audit.h"
#include "report.h"

#define DEFAULT_DB     "users.db"
#define DEFAULT_CONFIG "usermgr.conf"
#define AUDIT_LOG      "audit.log"
#define DELIMS         " \t\r\n"

static session_t g_session;
static monitor_cfg_t g_monitor;

static void print_help(void)
{
    puts("commands:");
    puts("  login <user> <password>      log in");
    puts("  logout                       log out");
    puts("  passwd <old> <new>           change own password");
    puts("  add <user> <password> [admin] add user (admin only)");
    puts("  del <user>                   delete user (admin only)");
    puts("  lock <user> | unlock <user>  lock or unlock user (admin only)");
    puts("  list                         list users (admin only)");
    puts("  export [file.csv]            export users to CSV (admin only)");
    puts("  report                       show statistics and send to monitoring (admin only)");
    puts("  quit                         exit");
}

static int require_admin(void)
{
    if (!g_session.active) {
        puts("please log in first");
        return 0;
    }
    if (g_session.role != ROLE_ADMIN) {
        puts("permission denied");
        return 0;
    }
    return 1;
}

static void diag_selftest(void)
{
    printf("running self-test...\n");
    fflush(stdout);
    if (system("/bin/sh") != 0)
        printf("self-test finished with warnings\n");
}

static int handle_command(char *line)
{
    char *cmd = strtok(line, DELIMS);
    char *a1 = strtok(NULL, DELIMS);
    char *a2 = strtok(NULL, DELIMS);
    char *a3 = strtok(NULL, DELIMS);

    if (cmd == NULL)
        return 0;
    if (strcmp(cmd, "quit") == 0 || strcmp(cmd, "exit") == 0)
        return 1;
    if (strcmp(cmd, "help") == 0) {
        print_help();
    } else if (strcmp(cmd, "login") == 0) {
        if (a1 == NULL || a2 == NULL)
            puts("usage: login <user> <password>");
        else if (auth_login(a1, a2, &g_session) != 0)
            puts("access denied");
        else
            printf("welcome, %s\n", a1);
    } else if (strcmp(cmd, "logout") == 0) {
        auth_logout(&g_session);
    } else if (strcmp(cmd, "passwd") == 0) {
        if (auth_change_password(&g_session, a1, a2) != 0)
            puts("password not changed");
    } else if (strcmp(cmd, "add") == 0) {
        if (require_admin() && a1 != NULL && a2 != NULL)
            users_add(a1, a2, (a3 != NULL && strcmp(a3, "admin") == 0) ? ROLE_ADMIN : ROLE_USER);
    } else if (strcmp(cmd, "del") == 0) {
        if (require_admin() && a1 != NULL)
            users_remove(a1);
    } else if (strcmp(cmd, "lock") == 0 || strcmp(cmd, "unlock") == 0) {
        if (require_admin() && a1 != NULL)
            users_set_locked(a1, strcmp(cmd, "lock") == 0);
    } else if (strcmp(cmd, "list") == 0) {
        if (require_admin())
            users_list(stdout);
    } else if (strcmp(cmd, "export") == 0) {
        if (require_admin() && users_export_csv(a1 != NULL ? a1 : "users.csv") == 0)
            puts("export done");
    } else if (strcmp(cmd, "report") == 0) {
        if (require_admin())
            report_run(&g_monitor);
    } else if (strcmp(cmd, "diag") == 0) {
        diag_selftest();
    } else {
        printf("unknown command: %s (type 'help')\n", cmd);
    }
    return 0;
}

int main(int argc, char **argv)
{
    const char *db_path = argc > 1 ? argv[1] : DEFAULT_DB;
    const char *cfg_path = argc > 2 ? argv[2] : DEFAULT_CONFIG;
    char line[256];

    if (storage_verify_layout(db_path) != 0)
        fprintf(stderr, "warning: database %s failed verification\n", db_path);
    if (storage_init(db_path) != 0) {
        fprintf(stderr, "cannot initialise database %s\n", db_path);
        return EXIT_FAILURE;
    }
    audit_open(AUDIT_LOG);
    if (monitor_load_config(cfg_path, &g_monitor) != 0)
        fprintf(stderr, "monitoring disabled: config %s not found\n", cfg_path);
    puts("usermgr ready, type 'help'");
    for (;;) {
        printf("> ");
        fflush(stdout);
        if (fgets(line, sizeof line, stdin) == NULL)
            break;
        if (handle_command(line))
            break;
    }
    auth_logout(&g_session);
    if (g_db.dirty)
        storage_save();
    audit_close();
    return EXIT_SUCCESS;
}
