#ifndef STORAGE_H
#define STORAGE_H

int storage_verify_layout(const char *path);
int storage_load(const char *path);
int storage_init(const char *path);
int storage_save(void);
int storage_delete_record(const char *login);

#endif
