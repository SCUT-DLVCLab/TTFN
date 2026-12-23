import logging


def get_logger(filename, verbosity=1, name=None, distributed_rank=0):
    if distributed_rank > 0:
        logger_not_root = logging.getLogger(name=__name__)
        logger_not_root.propagate = False
        return logger_not_root
    level_dict = {0: logging.DEBUG, 1: logging.INFO, 2: logging.WARNING}
    formatter = logging.Formatter("[%(asctime)s][%(filename)s][%(levelname)s] %(message)s")
    logger = logging.getLogger(name)
    logger.setLevel(level_dict[verbosity])

    fh = logging.FileHandler(filename, "a")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)
    return logger
